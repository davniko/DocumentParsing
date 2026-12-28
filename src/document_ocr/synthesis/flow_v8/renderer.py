"""Stage 0C: Calibrated Blank+Writer Renderer for Flow V8 (Guillotine-R38).

Fixes ALL six verified defects in D6 from first principles:
1. Single-padding font-measured first-line capacity (`fit_text_into_box`), never double-subtracting
   `pad_y` and recovering the ~50% of genuinely occupied real fields rejected by Flow V7's bridge.
2. Zero silent atomic-ID slicing (`_wrap_text` `cur[:max_chars]` eliminated): every fit decision
   returns a structured `CellFitResult` recording exact overflow or refusal!
3. Unified `TableColumnPlan`: one ordered plan binds `(col_id, semantic_function, title, x_left,
   x_right, align, header_divider_left, body_divider_left)` across BOTH headers and body rows,
   keeps `first_col_inset` separate from interior cuts, assigns description dynamically using
   count + widest-column prior (including 3-col first-column support), and reads real equipment
   types from shipment facts (removing the hardcoded `"40'HC"`!).
4. Single immutable `CarrierIdentity` per blank packet controlling logo, header info, sidebar
   notice, agent signature, and legal text — 0% Meridian/Vectra/Pacific Crest contradictions!
5. Explicit safe rotated `90 deg` margin sidebar placement with exact
   `compute_text_line_ink_box_norm` verification and strict `check_horizontal_ink_bounds=True`
   validation before emitting PDF bytes.
6. Supports all 4 page roles (`cover_bl`, `continuation_rider`, `hybrid_rider`, `legal_terms`) and
   emits exact expected ground-truth captions & entered values per region for PP-OCRv6 gates.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from document_ocr.synthesis.flow_v8.physical_form import (
    NORMALIZED_SIZE_TOLERANCE,
    primary_cargo_region,
    resolve_page_border_segments,
)
from document_ocr.synthesis.flow_v8.schema import (
    ATOMIC_IDENTIFIER_ROLES,
    BoxTuple,
    CarrierIdentity,
    CompiledPageRecord,
    OverlayItem,
    TableColumnPlan,
    TableTrackEvidence,
)
from document_ocr.synthesis.flow_v8.table_delivery import (
    HEADER_MIN_TZ,
    HEADER_SIDE_PADDING_PT,
    HEADER_VERTICAL_PADDING_PT,
    TABLE_MIN_FONT_PT,
    cargo_title_width_pt,
)
from document_ocr.synthesis.flow_v8.table_semantics import TableOrderPrior, bind_columns
from document_ocr.synthesis.flow_v8.tree_codec import resolve_tree_boxes
from document_ocr.synthesis.vector_pdf.metrics import (
    FIRST_LINE_GLYPH_RATIO,
    OPTICAL_CLEARANCE_PT,
    CellFitResult,
    calibrate_font_size_pt,
    estimate_text_width_pt,
    fit_text_into_box,
)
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

# 100% fictional synthetic carrier profiles — ONE immutable identity governs the entire packet!
CARRIER_IDENTITIES: tuple[CarrierIdentity, ...] = (
    CarrierIdentity(
        carrier_id="nordic_horizon",
        carrier_name="NORDIC HORIZON MARITIME LINE",
        short_brand="NORDIC HORIZON",
        scac="NHML",
        hq_line1="HAVNEGADE 44, 1058 COPENHAGEN, DENMARK",
        hq_line2="TEL +45 33 14 82 00  WWW.NORDICHORIZON.EXAMPLE",
        agent_name="NORDIC HORIZON MARITIME AGENCIES AS AGENT",
        form_rev_code="NHML-BL-2026-REV4",
        sidebar_notice="NORDIC HORIZON MARITIME LINE - ORIGINAL BILL OF LADING FORM NHML-BL-2026",
        accent_rgb=(0.07, 0.21, 0.39),
        caption_font="Helvetica",
        caption_bold_font="Helvetica-Bold",
        entry_font="Courier",
        entry_bold_font="Courier-Bold",
    ),
    CarrierIdentity(
        carrier_id="pacific_crest",
        carrier_name="PACIFIC CREST CONTAINER LINES",
        short_brand="PACIFIC CREST",
        scac="PCCL",
        hq_line1="1200 HARBOR BLVD, LONG BEACH, CA 90802 USA",
        hq_line2="TEL +1 562 555 0194  WWW.PACIFICCREST.EXAMPLE",
        agent_name="PACIFIC CREST SHIPPING AGENCIES INC. AS AGENT",
        form_rev_code="PCCL-COMB-2026",
        sidebar_notice="PACIFIC CREST CONTAINER LINES - COMBINED TRANSPORT B/L FORM PCCL-2026",
        accent_rgb=(0.08, 0.28, 0.24),
        caption_font="Helvetica",
        caption_bold_font="Helvetica-Bold",
        entry_font="Helvetica",
        entry_bold_font="Helvetica-Bold",
    ),
    CarrierIdentity(
        carrier_id="vectra_ocean",
        carrier_name="VECTRA OCEAN FREIGHT CO. LTD.",
        short_brand="VECTRA OCEAN",
        scac="VOFC",
        hq_line1="18 RAFFLES QUAY, SINGAPORE 048582",
        hq_line2="TEL +65 6555 0148  WWW.VECTRAOCEAN.EXAMPLE",
        agent_name="VECTRA MARITIME SINGAPORE PTE LTD AS AGENT",
        form_rev_code="VOFC-OCN-26B",
        sidebar_notice="VECTRA OCEAN FREIGHT CO. LTD. - PORT TO PORT BILL OF LADING REV 26B",
        accent_rgb=(0.14, 0.14, 0.18),
        caption_font="Times-Roman",
        caption_bold_font="Times-Bold",
        entry_font="Courier",
        entry_bold_font="Courier-Bold",
    ),
    CarrierIdentity(
        carrier_id="cobalt_meridian",
        carrier_name="COBALT MERIDIAN SHIPPING S.A.",
        short_brand="COBALT MERIDIAN",
        scac="CMSA",
        hq_line1="BOULEVARD DU MIDI 92, 13002 MARSEILLE, FRANCE",
        hq_line2="TEL +33 4 91 55 01 12  WWW.COBALTMERIDIAN.EXAMPLE",
        agent_name="COBALT MERIDIAN AGENCES MARITIMES AS AGENT",
        form_rev_code="CMSA-2026-01",
        sidebar_notice="COBALT MERIDIAN SHIPPING S.A. - NEGOTIABLE BILL OF LADING FORM 2026",
        accent_rgb=(0.32, 0.11, 0.12),
        caption_font="Helvetica",
        caption_bold_font="Helvetica-Bold",
        entry_font="Helvetica",
        entry_bold_font="Helvetica-Bold",
    ),
    CarrierIdentity(
        carrier_id="hanseatic_star",
        carrier_name="HANSEATIC STAR LINER GMBH",
        short_brand="HANSEATIC STAR",
        scac="HSLG",
        hq_line1="BALLINDAMM 25, 20095 HAMBURG, GERMANY",
        hq_line2="TEL +49 40 555 0172  WWW.HANSEATICSTAR.EXAMPLE",
        agent_name="HANSEATIC STAR LINER AGENCIES GMBH AS AGENT",
        form_rev_code="HSLG-BL-99",
        sidebar_notice="HANSEATIC STAR LINER GMBH - OCEAN BILL OF LADING FORM HSLG-99",
        accent_rgb=(0.10, 0.18, 0.30),
        caption_font="Helvetica",
        caption_bold_font="Helvetica-Bold",
        entry_font="Courier",
        entry_bold_font="Courier-Bold",
    ),
    CarrierIdentity(
        carrier_id="solaris_transocean",
        carrier_name="SOLARIS TRANSOCEAN CARRIERS",
        short_brand="SOLARIS LINE",
        scac="STOC",
        hq_line1="MAASBOULEVARD 110, 3011 TX ROTTERDAM, NL",
        hq_line2="TEL +31 10 555 0166  WWW.SOLARISLINE.EXAMPLE",
        agent_name="SOLARIS PORT SERVICES B.V. AS AGENT",
        form_rev_code="STOC-SWB-2026",
        sidebar_notice="SOLARIS TRANSOCEAN CARRIERS - BILL OF LADING FORM STOC-2026",
        accent_rgb=(0.18, 0.22, 0.10),
        caption_font="Times-Roman",
        caption_bold_font="Times-Bold",
        entry_font="Helvetica",
        entry_bold_font="Helvetica-Bold",
    ),
)

_ROLE_CAPTIONS: dict[str, str] = {
    "shipper": "SHIPPER / EXPORTER",
    "consignee": "CONSIGNEE",
    "notify": "NOTIFY PARTY",
    "also_notify": "ALSO NOTIFY PARTY",
    "forwarding_agent": "FORWARDING AGENT",
    "delivery_agent": "DELIVERY AGENT",
    "bl_number": "B/L NO.",
    "booking_ref": "BOOKING NO.",
    "export_refs": "EXPORT REFERENCES",
    "consignee_ref": "CONSIGNEE REFERENCE",
    "service_contract": "SERVICE CONTRACT",
    "scac_code": "SCAC",
    "other_ref_box": "REFERENCES",
    "pre_carriage": "PRE-CARRIAGE BY",
    "place_receipt": "PLACE OF RECEIPT",
    "vessel_voyage": "VESSEL / VOYAGE NO.",
    "vessel_only": "OCEAN VESSEL",
    "voyage_only": "VOYAGE NO.",
    "port_loading": "PORT OF LOADING",
    "port_discharge": "PORT OF DISCHARGE",
    "place_delivery": "PLACE OF DELIVERY",
    "final_dest": "FINAL DESTINATION",
    "other_route_box": "ROUTING INSTRUCTIONS",
    "movement_or_service_type": "SERVICE TYPE",
    "total_pkgs_or_ctrs_words": "TOTAL PACKAGES / CONTAINERS (IN WORDS)",
    "carrier_receipt": "CARRIER'S RECEIPT",
    "declared_value": "DECLARED VALUE",
    "freight_charges": "FREIGHT & CHARGES",
    "freight_payable": "FREIGHT PAYABLE AT",
    "freight_totals": "TOTAL PREPAID / COLLECT",
    "num_originals": "NO. OF ORIGINAL B/L",
    "issue_place_date": "PLACE AND DATE OF ISSUE",
    "place_of_issue": "PLACE OF ISSUE",
    "date_of_issue": "DATE OF ISSUE",
    "signature": "SIGNED ON BEHALF OF CARRIER",
    "sob_stamp": "SHIPPED ON BOARD",
    "page_number": "PAGE",
    "document_title": "BILL OF LADING",
    "container_header": "CONTAINER / SEAL / TYPE / WEIGHT / CBM",
    "container_schedule_band": "CONTAINER SCHEDULE",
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

_PARTY_ROLES: frozenset[str] = frozenset(
    {
        "shipper",
        "consignee",
        "notify",
        "also_notify",
        "forwarding_agent",
        "delivery_agent",
    }
)

_LEGAL_CLAUSE_LINES: tuple[str, ...] = (
    "RECEIVED by the Carrier from the Shipper in apparent good order and condition unless",
    "otherwise indicated herein, the Goods or container(s) or package(s) said to contain",
    "the cargo herein mentioned, to be carried subject to all terms and conditions on the",
    "face and reverse hereof from place of receipt or port of loading to port of discharge",
    "or place of delivery shown herein. One original Bill of Lading duly endorsed must be",
    "surrendered in exchange for the Goods. Applicable maritime law and jurisdiction apply.",
)

_LEGAL_TERMS_PARAS: tuple[str, ...] = (
    "1. DEFINITIONS. Carrier means the carrier named on the face of this Bill of Lading. "
    "Merchant includes the Shipper, Consignee, Holder, Receiver, and Owner of the Goods.",
    "2. CARRIER TARIFF. The terms and conditions of the Carrier applicable Tariff are "
    "incorporated herein and copies of relevant provisions may be obtained on written request.",
    "3. WARRANTY. Merchant warrants authority to agree to these terms on behalf of all "
    "persons owning or entitled to possession of the Goods or Containers.",
    "4. SUB-CONTRACTING AND INDEMNITY. Carrier shall be entitled to sub-contract on any terms "
    "the whole or any part of the carriage, loading, unloading, storing, and handling.",
    "5. CARRIER RESPONSIBILITY. Port-to-port and multimodal liability regimes apply strictly "
    "per mandatory Hague-Visby Rules or applicable national maritime statute.",
    "6. CLAUSE PARAMOUNT. Where carriage involves ports in jurisdictions adopting compulsory "
    "legislation, such Rules shall have statutory effect for the sea leg.",
    "7. PACKAGE LIMITATION. Compensation shall not exceed 2 SDR per kilogram of gross weight "
    "or 666.67 SDR per package or unit unless ad valorem value is declared.",
    "8. SHIPPER-PACKED CONTAINERS. If a container has not been stuffed by Carrier, Carrier "
    "shall not be liable for loss or damage caused by improper stowage or packing.",
    "9. INSPECTION OF GOODS. Carrier or any authorized authority may open any container or "
    "package at any time to inspect contents and verify declared particulars.",
    "10. DESCRIPTION OF GOODS. Particulars furnished by Merchant regarding marks, numbers, "
    "quantity, weight, measure, and contents are unknown to Carrier.",
    "11. DANGEROUS GOODS. No goods of dangerous, inflammable, radioactive, or noxious nature "
    "may be tendered without prior written consent and complete IMDG declaration.",
    "12. DECK CARGO AND LIVESTOCK. Goods stuffed in containers may be carried on or under deck "
    "without notice to Merchant and shall participate in General Average.",
    "13. REFRIGERATED CARGO. Merchant undertakes not to tender cargo requiring temperature "
    "control without prior written notice of exact setpoint and ventilation.",
    "14. OPTIONAL STOWAGE. Carrier may stow goods in containers, trailers, lash barges, or "
    "other transport units consolidated with goods of other shippers.",
    "15. METHODS AND ROUTES OF CARRIAGE. Carrier may at any time without notice use any "
    "means of transport, transship, proceed by any route, or call at any port.",
    "16. MATTERS AFFECTING PERFORMANCE. If carriage is hindered by war, strike, congestion, "
    "quarantine, or ice, Carrier may discharge cargo at any safe convenient port.",
    "17. NOTIFICATION AND DELIVERY. Any mention of parties to be notified is solely for "
    "Carrier information and failure to notify shall not involve Carrier in liability.",
    "18. FCL MULTIPLE BILLS OF LADING. Goods covered by multiple bills stuffed in one FCL "
    "container will be delivered only upon surrender of all relevant bills.",
    "19. GENERAL AVERAGE. General Average shall be adjusted, stated, and settled at any port "
    "or place at Carrier option in accordance with the York-Antwerp Rules.",
    "20. BOTH-TO-BLAME COLLISION. If the carrying vessel collides with another ship as a "
    "result of negligence of both ships, Merchant shall indemnify Carrier per standard clause.",
    "21. FREIGHT AND CHARGES. Freight shall be deemed fully earned on receipt of Goods by "
    "Carrier and shall be paid non-returnable in full without set-off or deduction.",
    "22. LIEN. Carrier shall have a general lien on Goods and any documents relating thereto "
    "for all sums payable including freight, deadfreight, demurrage, and detention.",
    "23. AGENCY. Where Carrier issues this document for carriage performed by another actual "
    "carrier, every servant, agent, and sub-contractor receives Himalaya protection.",
    "24. NOTICE OF LOSS AND TIME BAR. Unless notice of loss or damage is given in writing "
    "within three days of delivery, removal is prima facie evidence of sound delivery.",
    "25. VARIATION OF CONTRACT. No servant or agent of Carrier has power to waive or vary "
    "any of the terms hereof unless specifically authorized in writing.",
    "26. SEVERABILITY. If any provision of this Bill of Lading is held invalid or "
    "unenforceable, the remaining provisions shall continue in full force and effect.",
    "27. HEADINGS. Clause headings are inserted for convenience of reference only and shall "
    "not affect the construction or interpretation of these terms.",
    "28. HEAVY LIFT AND OOG CARGO. Extra charges, craneage, and lashing expenses for out-of-"
    "gauge or heavy-lift pieces shall be solely for account of Merchant.",
    "29. DEMURRAGE AND DETENTION. Merchant shall return empty containers clean, odor-free, "
    "and undamaged to Carrier designated depot within tariff free time.",
    "30. LAW AND JURISDICTION. Except as otherwise provided herein, any dispute arising "
    "under this Bill of Lading shall be governed exclusively by maritime law at Carrier seat.",
)


@dataclass(frozen=True, slots=True)
class RenderRegionSpec:
    """Renderer-ready immutable description of one leaf compartment on a page."""

    region_id: str
    role: str
    region_kind: str
    box: BoxTuple
    borders: tuple[bool, bool, bool, bool]  # left, top, right, bottom
    caption_placement: str = "above"
    static_chrome_kind: str = "caption_only"
    caption_h_norm: float = 0.015
    orientation: str = "horizontal"


def freight_grid_owner(
    regions: Sequence[RenderRegionSpec],
    *,
    physical_contract: bool,
    plan: TableColumnPlan | None = None,
) -> RenderRegionSpec | None:
    """Bind the same eligible compartment in the planner, blank form and filled form.

    A payment prompt can share a role and even the same horizontal span as a grid.
    The minimum dimensions apply only to unclassified, proposed physical grids.
    """
    eligible = [
        r for r in regions
        if r.role == "freight_charges" and r.region_kind != "freight_panel"
        and (plan is None or (
            abs(r.box[0] - plan.owner_x1) <= NORMALIZED_SIZE_TOLERANCE
            and abs(r.box[2] - plan.owner_x2) <= NORMALIZED_SIZE_TOLERANCE
        ))
    ]
    table = next((r for r in eligible if r.region_kind == "freight_table"), None)
    if table is not None:
        return table
    return next(
        (
            r
            for r in eligible
            if not physical_contract
            or (
                r.box[2] - r.box[0] + NORMALIZED_SIZE_TOLERANCE >= 0.35
                and r.box[3] - r.box[1] + NORMALIZED_SIZE_TOLERANCE >= 0.036
            )
        ),
        None,
    )


def cargo_header_covers_plan(
    plan: TableColumnPlan,
    header_box: BoxTuple,
    page_width_pt: float = 595.28,
) -> bool:
    """Preflight every track. A narrow, fully overlapping strip can still exclude whole columns."""
    left, _, right, _ = header_box
    return all(
        (min(c.x_right, right) - max(c.x_left, left)) * page_width_pt
        >= cargo_title_width_pt(c.title)
        for c in plan.columns
    )


@dataclass(frozen=True, slots=True)
class RenderPageBlueprint:
    """Renderer-ready immutable blueprint for one page (from oracle record OR Flow V8 model)."""

    page_id: str
    page_role: str
    form_style: str
    has_freight_grid: bool
    aspect_ratio: float
    frame: BoxTuple
    regions: tuple[RenderRegionSpec, ...]
    overlays: tuple[OverlayItem, ...]
    cargo_plan: TableColumnPlan | None
    freight_plan: TableColumnPlan | None
    page_number: int = 1
    total_pages: int = 1


def align_rider_table_header(
    page: RenderPageBlueprint, page_width_pt: float
) -> RenderPageBlueprint:
    """Extend a detached rider heading only through unoccupied space above its own body."""
    if page.page_role not in ("continuation_rider", "hybrid_rider") or page.cargo_plan is None:
        return page
    headers = [r for r in page.regions if r.role == "cargo_header"]
    if not headers or any(
        cargo_header_covers_plan(page.cargo_plan, h.box, page_width_pt) for h in headers
    ):
        return page
    body = primary_cargo_region(page.regions)
    if body is None or len(headers) != 1:
        raise ValueError(f"{page.page_id}: ambiguous rider header owner")
    header = headers[0]
    x1, y1, x2, y2 = header.box
    lo = min(x1, body.box[0])
    hi = max(x2, body.box[2])
    if (
        abs(y2 - body.box[1]) > NORMALIZED_SIZE_TOLERANCE
        or min(x2, body.box[2]) <= max(x1, body.box[0])
        or not cargo_header_covers_plan(page.cargo_plan, body.box, page_width_pt)
    ):
        raise ValueError(f"{page.page_id}: disconnected rider header and cargo body")
    for other in page.regions:
        if other is header:
            continue
        left, top, right, bottom = other.box
        if (
            min(hi, right) - max(lo, left) > NORMALIZED_SIZE_TOLERANCE
            and min(y2, bottom) - max(y1, top) > NORMALIZED_SIZE_TOLERANCE
        ):
            raise ValueError(f"{page.page_id}: occupied space beside rider heading")
    widened = replace(header, box=(lo, y1, hi, y2))
    return replace(page, regions=tuple(widened if r is header else r for r in page.regions))


@dataclass(frozen=True, slots=True)
class ExpectedFieldTrace:
    """Ground-truth trace of one rendered field for strict Stage 0C & Stage 2 PP-OCRv6 gates."""

    region_id: str
    role: str
    expected_caption: str | None
    expected_value: str | None
    rendered_lines: tuple[str, ...]
    box: BoxTuple
    fit_result: CellFitResult | None
    is_equipment_id: bool = False
    is_bl_number: bool = False


@dataclass(frozen=True, slots=True)
class RenderedPageBundle:
    """Complete rendered blank + filled VectorPageSpec pair plus structured audit diagnostics."""

    blank_spec: VectorPageSpec
    filled_spec: VectorPageSpec
    carrier: CarrierIdentity
    field_traces: tuple[ExpectedFieldTrace, ...]
    fillable_total: int
    fillable_populated: int
    refused_too_small: int
    vertical_overflows: int
    horizontal_overflows: int
    atomic_token_failures: int
    sidebar_count: int
    carrier_contradictions: int
    cargo_plan: TableColumnPlan | None
    freight_plan: TableColumnPlan | None


@dataclass(frozen=True, slots=True)
class SyntheticCargoRow:
    container_id: str
    seal_no: str
    equipment_type: str
    packages: str
    description: str
    gross_weight: str
    measurement: str


@dataclass(frozen=True, slots=True)
class SyntheticFreightRow:
    code: str
    charge: str
    basis: str
    rate: str
    currency: str
    prepaid: str
    collect: str
    rated_quantity: str


@dataclass(frozen=True, slots=True)
class SyntheticShipment:
    """Structured synthetic shipment facts (supporting both standard and 4-8 line stress tests)."""

    bl_number: str
    booking_ref: str
    export_refs: str
    consignee_ref: str
    service_contract: str
    shipper: str
    consignee: str
    notify: str
    also_notify: str
    forwarding_agent: str
    delivery_agent: str
    pre_carriage: str
    place_receipt: str
    vessel: str
    voyage: str
    port_loading: str
    port_discharge: str
    place_delivery: str
    final_dest: str
    movement_type: str
    total_pkgs_words: str
    carrier_receipt: str
    declared_value: str
    freight_payable: str
    freight_totals: str
    num_originals: str
    place_of_issue: str
    date_of_issue: str
    sob_stamp_text: str
    cargo_rows: tuple[SyntheticCargoRow, ...]
    freight_rows: tuple[SyntheticFreightRow, ...]


def sample_carrier_identity(seed: int) -> CarrierIdentity:
    """Deterministically pick ONE immutable `CarrierIdentity` for an entire blank packet."""
    return CARRIER_IDENTITIES[seed % len(CARRIER_IDENTITIES)]


def sample_synthetic_shipment(
    seed: int,
    carrier: CarrierIdentity,
    *,
    party_stress_mode: bool = False,
) -> SyntheticShipment:
    """Generate realistic fictional maritime shipment facts coherent with `carrier`."""
    rng = random.Random(seed + 1337)
    bl_num = f"{carrier.scac}{rng.randint(10000000, 99999999)}"
    booking = f"BK{rng.randint(2400000, 9999999)}"
    sc_no = f"SC-{rng.randint(26000, 99999)}"
    exp_ref = f"EXP-{rng.randint(10000, 99999)}"
    cnee_ref = f"PO-{rng.randint(400000, 899999)}"

    vessels = (
        ("MV NORDIC VENTURE", "042E"),
        ("MV PACIFIC HARMONY", "118W"),
        ("MV VECTRA HORIZON", "209N"),
        ("MV BALTIC AURORA", "087S"),
        ("MV MERIDIAN TRADER", "314E"),
        ("MV SOLARIS WAVE", "502W"),
    )
    vessel, voyage = vessels[rng.randrange(len(vessels))]

    routes = (
        (
            "SHANGHAI, CHINA",
            "SHANGHAI, CN",
            "ROTTERDAM, NL",
            "ROTTERDAM, NETHERLANDS",
            "DUISBURG, DE",
        ),
        ("NINGBO, CHINA", "NINGBO, CN", "HAMBURG, DE", "HAMBURG, GERMANY", "MUNICH, DE"),
        ("BUSAN, KOREA", "BUSAN, KR", "LONG BEACH, US", "LOS ANGELES, CA USA", "CHICAGO, IL USA"),
        ("SHENZHEN, CHINA", "YANTIAN, CN", "FELIXSTOWE, UK", "FELIXSTOWE, UK", "BIRMINGHAM, UK"),
        ("HO CHI MINH, VN", "CAT LAI, VN", "ANTWERP, BE", "ANTWERP, BELGIUM", "BRUSSELS, BE"),
    )
    receipt, pol, pod, deliv, fdest = routes[rng.randrange(len(routes))]

    if party_stress_mode:
        # Realistic 5-7 line international shipper/consignee/notify blocks with tax/EORI/tel/email!
        shipper = (
            "EASTERN PRECISION INDUSTRIAL MFG. CO. LTD.\n"
            "NO. 888 BINHAI HIGH-TECH INDUSTRIAL PARK\n"
            "BUILDING C, ZONE 4, BEILUN DISTRICT\n"
            "NINGBO 315800, ZHEJIANG PROVINCE, CHINA\n"
            "USCI: 91330206MA2819402K  TEL: +86 574 5550 1822\n"
            "EMAIL: EXPORT.DOCS@EASTERNPRECISION.EXAMPLE"
        )
        consignee = (
            "EUROTECH AUTOMATION DISTRIBUTION GMBH\n"
            "INDUSTRIESTRASSE 142, LOGISTIKZENTRUM NORD\n"
            "TOR 12, D-21107 HAMBURG, GERMANY\n"
            "EORI: DE448291053810294  VAT: DE294810539\n"
            "ATTN: IMPORT CUSTOMS DESK  TEL: +49 40 5550 9311\n"
            "EMAIL: IMPORTS@EUROTECH-AUTO.EXAMPLE"
        )
        notify = (
            "RHINE-ELBE CUSTOMS & LOGISTICS SERVICES GMBH\n"
            "AM SANDTORKAI 71, 20457 HAMBURG, GERMANY\n"
            "EORI: DE192847561029384  REF: HBG-2026-4418\n"
            "TEL: +49 40 5550 4400  FAX: +49 40 5550 4499\n"
            "EMAIL: CLEARANCE@RHINEELBE.EXAMPLE"
        )
    else:
        shipper = (
            "ORIENTAL PRECISION MACHINERY CO. LTD.\n"
            "88 INDUSTRIAL ROAD, PUDONG DISTRICT\n"
            "SHANGHAI 201203, CHINA\n"
            "TEL: +86 21 5550 1920"
        )
        consignee = (
            "NORTHSEA INDUSTRIAL SUPPLIES B.V.\n"
            "WAALHAVEN OOSTZIJDE 42\n"
            "3087 BM ROTTERDAM, NETHERLANDS\n"
            "VAT: NL819402751B01"
        )
        notify = (
            "DELTA PORT FORWARDING B.V.\nMAASVLAKTEWEG 18, 3199 LZ ROTTERDAM\nTEL: +31 10 555 0144"
        )

    equip_types = ("40'HC", "40'GP", "20'GP", "40'RF")
    eq1 = equip_types[rng.randrange(len(equip_types))]
    eq2 = equip_types[rng.randrange(len(equip_types))]
    c1_id = f"{carrier.scac}{rng.randint(1000000, 9999999)}"
    c2_id = f"{carrier.scac}{rng.randint(1000000, 9999999)}"
    s1 = f"SL{rng.randint(100000, 999999)}"
    s2 = f"SL{rng.randint(100000, 999999)}"

    cargo_rows = (
        SyntheticCargoRow(
            container_id=c1_id,
            seal_no=s1,
            equipment_type=eq1,
            packages="420 CTNS",
            description="ELECTRIC MOTORS AND PRECISION GEARBOX ASSEMBLIES HS 8501.52",
            gross_weight="14,820.00 KGS",
            measurement="48.500 CBM",
        ),
        SyntheticCargoRow(
            container_id=c2_id,
            seal_no=s2,
            equipment_type=eq2,
            packages="310 PLTS",
            description="INDUSTRIAL CONTROL CABINETS AND SENSOR MODULES HS 8537.10",
            gross_weight="11,450.00 KGS",
            measurement="39.200 CBM",
        ),
    )

    freight_rows = (
        SyntheticFreightRow("OFT", "OCEAN FREIGHT", eq1, "2,450.00", "USD", "4,900.00", "", "2"),
        SyntheticFreightRow("THC", "ORIGIN THC", eq1, "215.00", "USD", "430.00", "", "2"),
        SyntheticFreightRow("DOC", "DOC FEE", "B/L", "65.00", "USD", "65.00", "", "1"),
        SyntheticFreightRow("DTH", "DEST THC", eq1, "280.00", "EUR", "", "560.00", "2"),
    )

    return SyntheticShipment(
        bl_number=bl_num,
        booking_ref=booking,
        export_refs=exp_ref,
        consignee_ref=cnee_ref,
        service_contract=sc_no,
        shipper=shipper,
        consignee=consignee,
        notify=notify,
        also_notify="GLOBAL TRADE BROKERS LTD.\nHAMBURG, GERMANY",
        forwarding_agent="MERIDIAN FREIGHT FORWARDERS INTL.\nSHANGHAI, CHINA",
        delivery_agent=f"{carrier.agent_name}\n{pod}",
        pre_carriage="FEEDER BARGE",
        place_receipt=receipt,
        vessel=vessel,
        voyage=voyage,
        port_loading=pol,
        port_discharge=pod,
        place_delivery=deliv,
        final_dest=fdest,
        movement_type="CY / CY",
        total_pkgs_words="TWO (2) CONTAINERS / 730 PACKAGES ONLY",
        carrier_receipt="2 X CONTAINERS SAID TO CONTAIN",
        declared_value="N/A",
        freight_payable="PREPAID AT ORIGIN",
        freight_totals="USD 5,395.00 PREPAID / EUR 560.00 COLLECT",
        num_originals="THREE (3)",
        place_of_issue=pol.split(",")[0],
        date_of_issue="2026-11-18",
        sob_stamp_text="ON BOARD 18 NOV 2026",
        cargo_rows=cargo_rows,
        freight_rows=freight_rows,
    )


def build_unified_table_column_plan(
    table_name: Literal["cargo", "freight"],
    owner_x1: float,
    owner_x2: float,
    interior_cuts_rel: Sequence[float],
    *,
    first_col_inset_rel: float = 0.01,
    header_dividers: Sequence[bool] | None = None,
    body_dividers: Sequence[bool] | None = None,
    semantic_order: Sequence[str] | None = None,
    order_prior: TableOrderPrior | None = None,
) -> TableColumnPlan:
    """Bind the same ordered roles, titles and divider indices to header and body."""
    return bind_columns(
        table_name,
        owner_x1,
        owner_x2,
        interior_cuts_rel,
        inset=first_col_inset_rel,
        header=header_dividers,
        body=body_dividers,
        authored=(
            _assign_cargo_column_functions
            if table_name == "cargo"
            else _assign_freight_column_functions
        ),
        semantic_order=semantic_order,
        order_prior=order_prior,
    )


def _assign_cargo_column_functions(
    widths_rel: Sequence[float],
) -> list[tuple[str, str, TextAlign]]:
    """Assign coherent `(semantic_function, title, align)` per cargo column using width prior."""
    n = len(widths_rel)
    widest_idx = max(range(n), key=lambda i: widths_rel[i])

    if n == 1:
        return [("marks_packages_description", "MARKS, PKGS & DESCRIPTION OF GOODS", "left")]
    if n == 2:
        return [
            ("marks_packages_description", "MARKS & NOS. / DESCRIPTION OF GOODS", "left"),
            ("weight_and_measurement", "WEIGHT / MEAS", "right"),
        ]
    if n == 3:
        # Real 3-col B/Ls (345/375 in R38 audit): combined marks/pkgs/description in col 0,
        # followed by separate gross weight and measurement columns!
        if widest_idx == 0:
            return [
                ("marks_packages_description", "MARKS, PKGS & DESCRIPTION OF GOODS", "left"),
                ("gross_weight", "GROSS WEIGHT", "right"),
                ("measurement", "MEASUREMENT", "right"),
            ]
        return [
            ("marks_and_container", "CONTAINER / MARKS", "left"),
            ("description", "DESCRIPTION OF GOODS", "left"),
            ("weight_and_measurement", "GROSS WT / MEAS", "right"),
        ]
    if n == 4:
        # Place description in widest non-last column (tables.md: col 1 in 3/3 4-col, or col 2)
        desc_i = widest_idx if widest_idx in (1, 2) else 2
        if desc_i == 1:
            return [
                ("marks_and_container", "CONTAINER / SEAL", "left"),
                ("description", "DESCRIPTION OF GOODS", "left"),
                ("gross_weight", "GROSS WEIGHT", "right"),
                ("measurement", "MEASUREMENT", "right"),
            ]
        return [
            ("marks_and_container", "CONTAINER / SEAL", "left"),
            ("packages", "NO. OF PKGS", "left"),
            ("description", "DESCRIPTION OF GOODS", "left"),
            ("weight_and_measurement", "GROSS WT / MEAS", "right"),
        ]
    if n == 5:
        if widest_idx == 1:
            return [
                ("marks_and_container", "CONTAINER / SEAL", "left"),
                ("description", "DESCRIPTION OF GOODS", "left"),
                ("packages", "PKGS", "left"),
                ("gross_weight", "GROSS WEIGHT", "right"),
                ("measurement", "MEASUREMENT", "right"),
            ]
        return [
            ("marks_and_container", "CONTAINER / SEAL", "left"),
            ("packages", "NO. OF PKGS", "left"),
            ("description", "DESCRIPTION OF GOODS", "left"),
            ("gross_weight", "GROSS WEIGHT", "right"),
            ("measurement", "MEASUREMENT", "right"),
        ]
    if n == 6:
        # Authentic real 6-col B/L schemas (placement.md):
        # 1) 170/251 real 6-col covers have desc in col 2 followed by Gross, Tare, Measurement
        #    (0 real B/Ls place a standalone TYPE column between Description and Gross Weight!).
        # 2) 36/251 real 6-col covers have desc in col 3 with a narrow col 2 HM checkbox/flag
        #    (putting packages in col 1, never cramming packages into an 8-16pt col 2!).
        if widest_idx == 2:
            return [
                ("marks_and_container", "CONTAINER / SEAL", "left"),
                ("packages", "NO. OF PKGS", "left"),
                ("description", "DESCRIPTION OF GOODS", "left"),
                ("gross_weight", "GROSS WEIGHT", "right"),
                ("tare_weight", "TARE WEIGHT", "right"),
                ("measurement", "MEASUREMENT", "right"),
            ]
        if widest_idx == 3 and widths_rel[2] < 0.075:
            return [
                ("marks_and_container", "CONTAINER / SEAL", "left"),
                ("packages", "NO. OF PKGS", "left"),
                ("hm_flag", "HM", "center"),
                ("description", "DESCRIPTION OF GOODS", "left"),
                ("gross_weight", "GROSS WEIGHT", "right"),
                ("measurement", "MEASUREMENT", "right"),
            ]
        return [
            ("container_id", "CONTAINER NO.", "left"),
            ("seal_number", "SEAL NO.", "left"),
            ("packages", "PKGS", "left"),
            ("description", "DESCRIPTION OF GOODS", "left"),
            ("gross_weight", "GROSS WEIGHT", "right"),
            ("measurement", "MEASUREMENT", "right"),
        ]
    # 7+ columns: real multi-column schedule with separate tare column instead of fake TYPE
    base: list[tuple[str, str, TextAlign]] = [
        ("container_id", "CONTAINER", "left"),
        ("seal_number", "SEAL NO.", "left"),
        ("packages", "PKGS", "left"),
        ("description", "DESCRIPTION OF GOODS", "left"),
        ("gross_weight", "GROSS WT", "right"),
        ("tare_weight", "TARE WT", "right"),
        ("measurement", "VOL.", "right"),
    ]
    while len(base) < n:
        base.append(("hm_flag", "HM", "center"))
    return base[:n]


def _assign_freight_column_functions(
    widths_rel: Sequence[float],
) -> list[tuple[str, str, TextAlign]]:
    n = len(widths_rel)
    if n == 1:
        return [("charge_description", "FREIGHT & CHARGES", "left")]
    if n == 2:
        return [
            ("charge_description", "FREIGHT & CHARGES", "left"),
            ("amount", "AMOUNT", "right"),
        ]
    if n == 3:
        return [
            ("charge_description", "FREIGHT & CHARGES", "left"),
            ("prepaid", "PREPAID", "right"),
            ("collect", "COLLECT", "right"),
        ]
    if n == 4:
        return [
            ("charge_description", "FREIGHT & CHARGES", "left"),
            ("basis_or_rate", "RATE / BASIS", "right"),
            ("prepaid", "PREPAID", "right"),
            ("collect", "COLLECT", "right"),
        ]
    if n == 5:
        return [
            ("charge_description", "CHARGE", "left"),
            ("basis", "BASIS", "center"),
            ("rate", "RATE", "right"),
            ("prepaid", "PREPAID", "right"),
            ("collect", "COLLECT", "right"),
        ]
    if n == 6:
        return [
            ("charge_description", "CHARGE", "left"),
            ("basis", "BASIS", "center"),
            ("rate", "RATE", "right"),
            ("currency", "CURR", "center"),
            ("prepaid", "PREPAID", "right"),
            ("collect", "COLLECT", "right"),
        ]
    base: list[tuple[str, str, TextAlign]] = [
        ("charge_code", "CODE", "left"),
        ("charge_description", "CHARGE", "left"),
        ("basis", "BASIS", "center"),
        ("rate", "RATE", "right"),
        ("currency", "CURR", "center"),
        ("prepaid", "PREPAID", "right"),
        ("collect", "COLLECT", "right"),
    ]
    while len(base) < n:
        base.append(("amount", "TOTAL", "right"))
    return base[:n]


def _cargo_cell_value(fn: str, row: SyntheticCargoRow) -> tuple[str, bool]:
    """Return `(cell_text, is_atomic_equipment_id)` for one `TableColumnSpec.semantic_function`."""
    if fn == "container_id":
        return row.container_id, True
    if fn == "seal_number":
        return row.seal_no, True
    if fn == "marks_and_container":
        return f"{row.container_id}\nSEAL {row.seal_no}", True
    if fn == "equipment_type":
        return row.equipment_type, True
    if fn == "tare_weight":
        return "", False
    if fn == "hm_flag":
        return "", False
    if fn == "packages":
        return row.packages, False
    if fn == "description":
        return row.description, False
    if fn == "gross_weight":
        return row.gross_weight, False
    if fn == "measurement":
        return row.measurement, False
    if fn == "weight_and_measurement":
        return f"{row.gross_weight}\n{row.measurement}", False
    return f"{row.container_id} / {row.packages}\n{row.description}", False


def _freight_cell_value(fn: str, row: SyntheticFreightRow) -> str:
    if fn == "charge_code":
        return row.code
    if fn == "charge_description":
        return row.charge
    if fn == "rated_quantity":
        return row.rated_quantity
    if fn == "basis_or_rate":
        return f"{row.rate}/{row.basis}"
    if fn == "basis":
        return row.basis
    if fn == "rate":
        return row.rate
    if fn == "currency":
        return row.currency
    if fn == "prepaid":
        return row.prepaid
    if fn == "collect":
        return row.collect
    return row.prepaid or row.collect


def _region_entry_text(
    role: str,
    shipment: SyntheticShipment,
    page_number: int,
    total_pages: int,
) -> str | None:
    mapping: dict[str, str] = {
        "shipper": shipment.shipper,
        "consignee": shipment.consignee,
        "notify": shipment.notify,
        "also_notify": shipment.also_notify,
        "forwarding_agent": shipment.forwarding_agent,
        "delivery_agent": shipment.delivery_agent,
        "bl_number": shipment.bl_number,
        "booking_ref": shipment.booking_ref,
        "export_refs": shipment.export_refs,
        "consignee_ref": shipment.consignee_ref,
        "service_contract": shipment.service_contract,
        "scac_code": shipment.bl_number[:4],
        "other_ref_box": shipment.export_refs,
        "pre_carriage": shipment.pre_carriage,
        "place_receipt": shipment.place_receipt,
        "vessel_voyage": f"{shipment.vessel} / {shipment.voyage}",
        "vessel_only": shipment.vessel,
        "voyage_only": shipment.voyage,
        "port_loading": shipment.port_loading,
        "port_discharge": shipment.port_discharge,
        "place_delivery": shipment.place_delivery,
        "final_dest": shipment.final_dest,
        "other_route_box": f"VIA {shipment.port_discharge}",
        "movement_or_service_type": shipment.movement_type,
        "total_pkgs_or_ctrs_words": shipment.total_pkgs_words,
        "carrier_receipt": shipment.carrier_receipt,
        "declared_value": shipment.declared_value,
        "freight_payable": shipment.freight_payable,
        "freight_charges": shipment.freight_payable,
        "freight_totals": shipment.freight_totals,
        "num_originals": shipment.num_originals,
        "issue_place_date": f"{shipment.place_of_issue}, {shipment.date_of_issue}",
        "place_of_issue": shipment.place_of_issue,
        "date_of_issue": shipment.date_of_issue,
        "signature": f"SIGNED {shipment.date_of_issue}",
        "sob_stamp": shipment.sob_stamp_text,
        "page_number": f"PAGE {page_number} OF {total_pages}",
        "container_schedule_band": (
            f"{shipment.cargo_rows[0].container_id} / {shipment.cargo_rows[0].seal_no} "
            f"{shipment.cargo_rows[0].equipment_type}  {shipment.cargo_rows[0].gross_weight}"
        ),
    }
    return mapping.get(role)


def blueprint_from_compiled_record(record: CompiledPageRecord) -> RenderPageBlueprint:
    """Convert an exact-address `CompiledPageRecord` into a `RenderPageBlueprint`."""
    resolved = resolve_tree_boxes(record.tree, record.frame)
    form_style = record.form_style_v2 or record.form_style_proposal or "full_ruled"
    has_freight = (
        record.has_freight_table_v2
        if record.has_freight_table_v2 is not None
        else bool(record.has_freight_table_proposal)
    )

    regions: list[RenderRegionSpec] = []
    for li, leaf in enumerate(record.leaves):
        role = (
            leaf.semantic_role
            if leaf.v2_role_granted
            else (leaf.proposal_role or "other_static_box")
        )
        kind = leaf.region_kind if leaf.v2_kind_granted else (leaf.proposal_kind or "field_box")
        borders = tuple(
            bool(leaf.borders[s]) if leaf.v2_border_mask[s] else bool(leaf.proposal_borders[s])
            for s in range(4)
        )
        placement = leaf.caption_placement or "above"
        chrome = leaf.static_chrome_kind or "caption_only"
        cap_h = leaf.caption_h_norm if leaf.caption_h_norm is not None else 0.015
        regions.append(
            RenderRegionSpec(
                region_id=leaf.region_id,
                role=role,
                region_kind=kind,
                box=resolved[li],
                borders=borders,  # type: ignore[arg-type]
                caption_placement=placement,
                static_chrome_kind=chrome,
                caption_h_norm=cap_h,
                orientation=leaf.orientation,
            )
        )

    cargo_plan = _plan_from_table_evidence("cargo", record.cargo_table, regions, form_style)
    freight_plan = (
        _plan_from_table_evidence("freight", record.freight_table, regions, form_style)
        if has_freight
        else None
    )

    return RenderPageBlueprint(
        page_id=record.page_key,
        page_role=record.effective_page_role,
        form_style=form_style,
        has_freight_grid=has_freight and freight_plan is not None,
        aspect_ratio=record.aspect_ratio,
        frame=record.frame,
        regions=tuple(regions),
        overlays=record.overlays,
        cargo_plan=cargo_plan,
        freight_plan=freight_plan,
    )


def _plan_from_table_evidence(
    table_name: Literal["cargo", "freight"],
    track: TableTrackEvidence,
    regions: Sequence[RenderRegionSpec],
    form_style: str,
) -> TableColumnPlan | None:
    if table_name == "cargo":
        owner = primary_cargo_region(regions) or next(
            (r for r in regions if r.role == "cargo_header"), None
        )
    else:
        owner = freight_grid_owner(regions, physical_contract=False)
    if owner is None:
        return None
    ox1, _, ox2, _ = owner.box
    span = ox2 - ox1
    if span < 0.10:
        return None

    # Diagnostic reconstruction requires a supported count, including an explicit
    # zero. A missing interior cut may never turn the next column into its neighbor.
    target_k = track.supported_count
    if not target_k or owner.region_id not in (track.owner_body_id, track.owner_header_id):
        return None
    gap_by_k = {
        g.k: g
        for g in track.gap_intervals
        if g.attr_agreed and g.owner_rel_lo is not None and g.owner_rel_hi is not None
    }
    interior_rel: list[float] = []
    h_divs: list[bool] = []
    b_divs: list[bool] = []
    for k in range(1, target_k):
        cut = track.interior_cuts_rel[k - 1] if track.interior_cut_mask[k - 1] else None
        if cut is None and track.corroborated_count is not None:
            gap = gap_by_k.get(k)
            if gap is not None:
                assert gap.owner_rel_lo is not None and gap.owner_rel_hi is not None
                cut = (gap.owner_rel_lo + gap.owner_rel_hi) / 2
            else:
                x = track.proposal_x_starts[k]
                left, right = track.owner_x1, track.owner_x2
                if x is not None and left is not None and right is not None and right > left:
                    cut = (x - left) / (right - left)
        if cut is None or not (interior_rel[-1] if interior_rel else 0.0) < cut < 1:
            return None
        interior_rel.append(cut)
        h_divs.append(
            bool(track.header_dividers[k])
            if track.header_divider_mask[k]
            else form_style != "borderless_overlay"
        )
        b_divs.append(
            bool(track.body_dividers[k])
            if track.body_divider_mask[k]
            else form_style == "full_ruled"
        )

    inset_rel = (
        track.first_col_inset_rel
        if track.first_col_inset_mask and track.first_col_inset_rel is not None
        else 0.01
    )
    return build_unified_table_column_plan(
        table_name,
        ox1,
        ox2,
        interior_rel,
        first_col_inset_rel=inset_rel,
        header_dividers=h_divs,
        body_dividers=b_divs,
        semantic_order=track.semantic_order,
    )


def _select_safe_sidebar_box(
    overlay: OverlayItem,
    frame: BoxTuple,
    page_w_pt: float,
    page_h_pt: float,
    notice_text: str,
    font_family: str,
) -> tuple[BoxTuple, float, float, str] | None:
    """Place a rotated `90 deg` margin sidebar outside `frame` with bounded vertical ink."""
    fx1, _fy1, fx2, _fy2 = frame
    strip_w_min = 9.0 / page_w_pt
    margin_gap = 3.0 / page_w_pt

    # Choose explicit margin strip strictly outside the active form frame so it cannot hit cargo.
    if overlay.side == "right" and (1.0 - fx2) >= strip_w_min + margin_gap:
        sx1 = min(1.0 - strip_w_min, fx2 + margin_gap)
        sx2 = min(0.996, sx1 + strip_w_min)
    elif fx1 >= strip_w_min + margin_gap:
        sx2 = max(strip_w_min, fx1 - margin_gap)
        sx1 = max(0.004, sx2 - strip_w_min)
    elif (1.0 - fx2) >= strip_w_min + margin_gap:
        sx1 = min(1.0 - strip_w_min, fx2 + margin_gap)
        sx2 = min(0.996, sx1 + strip_w_min)
    else:
        return None  # No safe margin space outside frame — omit rather than collide!

    sy1 = max(0.06, min(overlay.box[1], 0.30))
    sy2 = min(0.94, max(overlay.box[3], sy1 + 0.38))
    if sy2 - sy1 < 0.22:
        sy1, sy2 = 0.25, 0.85

    avail_h_pt = (sy2 - sy1) * page_h_pt
    fs = 5.4
    natural_w = estimate_text_width_pt(notice_text, font_family, fs)  # type: ignore[arg-type]
    if natural_w <= avail_h_pt:
        tz = 100.0
        txt = notice_text
    elif natural_w * 0.72 <= avail_h_pt:
        tz = round(100.0 * avail_h_pt / natural_w, 1)
        txt = notice_text
    else:
        # Use shorter coherent notice from the SAME carrier identity if margin strip is short
        short_txt = notice_text.split(" - ")[0].strip()
        short_w = estimate_text_width_pt(short_txt, font_family, fs)  # type: ignore[arg-type]
        if short_w * 0.72 > avail_h_pt:
            return None
        tz = min(100.0, round(100.0 * avail_h_pt / max(short_w, 1.0), 1))
        txt = short_txt

    return (sx1, sy1, sx2, sy2), fs, tz, txt


def render_v8_page(
    blueprint: RenderPageBlueprint,
    carrier: CarrierIdentity,
    shipment: SyntheticShipment,
    *,
    page_width_pt: float = 595.28,
    validate: bool = True,
    use_single_owner_strokes: bool = True,
) -> RenderedPageBundle:
    """Render matched `(blank_spec, filled_spec)` Vector PDF pages with zero silent truncation."""
    aspect = max(0.50, min(1.50, blueprint.aspect_ratio))
    page_h_pt = page_width_pt / aspect
    border_weight: BorderWeight = "none" if blueprint.form_style == "borderless_overlay" else "thin"
    stroke_rgb = (0.18, 0.18, 0.18)
    caption_rgb = (0.12, 0.12, 0.12)
    entry_rgb = (0.04, 0.04, 0.04)

    rects: list[VectorRect] = []
    rules: list[VectorRule] = []
    blank_lines: list[VectorTextLine] = []
    clerk_lines: list[VectorTextLine] = []
    traces: list[ExpectedFieldTrace] = []

    fillable_total = 0
    fillable_populated = 0
    refused_too_small = 0
    vertical_overflows = 0
    horizontal_overflows = 0
    atomic_token_failures = 0

    # Identify unique freight grid owner (only when blueprint has freight grid + plan).
    freight_grid_id: str | None = None
    if blueprint.has_freight_grid and blueprint.freight_plan is not None:
        fr_owner = freight_grid_owner(
            blueprint.regions, plan=blueprint.freight_plan, physical_contract=False
        )
        if fr_owner is None:
            raise ValueError(f"{blueprint.page_id}: no matching freight grid owner")
        freight_grid_id = fr_owner.region_id

    # Single-padding constants (NEVER subtracted twice!)
    pad_x_pt = 2.4
    pad_y_pt = 1.6
    optical_cap_gap_pt = 1.2
    pad_x = pad_x_pt / page_width_pt
    pad_y = pad_y_pt / page_h_pt

    if use_single_owner_strokes:
        rules.extend(
            resolve_page_border_segments(
                blueprint.regions,
                frame=blueprint.frame,
                form_style=blueprint.form_style,
                has_freight_grid=blueprint.has_freight_grid,
                border_weight=border_weight,
                stroke_rgb=stroke_rgb,
                page_role=blueprint.page_role,
            )
        )

    for reg in blueprint.regions:
        x1, y1, x2, y2 = reg.box
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 1e-4 or bh <= 1e-4:
            continue

        # 1. Per-side borders (single-owner edge segments eliminate doubled walls & phantom panels!)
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

        # 2. Static brand / title / legal / cargo header rendering (100% coherent with `carrier`!)
        if reg.role == "brand_logo":
            if not carrier.is_unbranded and carrier.short_brand:
                _emit_static_centered(
                    blank_lines,
                    carrier.short_brand,
                    reg.box,
                    page_width_pt,
                    page_h_pt,
                    carrier.caption_bold_font,
                    max_fs=11.0,
                    color_rgb=carrier.accent_rgb,
                    region_id=reg.region_id,
                )
            continue

        if reg.role == "document_title":
            title_txt = (
                "CONTINUATION SHEET - BILL OF LADING"
                if blueprint.page_role in ("continuation_rider", "hybrid_rider")
                else (
                    "TERMS AND CONDITIONS OF CARRIAGE"
                    if blueprint.page_role == "legal_terms"
                    else "BILL OF LADING"
                )
            )
            _emit_static_centered(
                blank_lines,
                title_txt,
                reg.box,
                page_width_pt,
                page_h_pt,
                carrier.caption_bold_font,
                max_fs=10.5,
                color_rgb=caption_rgb,
                region_id=reg.region_id,
            )
            continue

        if reg.role == "carrier_header_info":
            if not carrier.is_unbranded and carrier.carrier_name:
                hdr_parts = [
                    p
                    for p in (carrier.carrier_name, carrier.hq_line1, carrier.hq_line2)
                    if p and p.strip()
                ]
                hdr_text = "\n".join(hdr_parts)
                _emit_static_block(
                    blank_lines,
                    hdr_text,
                    reg.box,
                    page_width_pt,
                    page_h_pt,
                    carrier.caption_font,
                    nom_fs=6.0,
                    min_fs=4.6,
                    color_rgb=caption_rgb,
                    region_id=reg.region_id,
                )
            continue

        if reg.role in (
            "legal_prose",
            "legal_col_1",
            "legal_col_2",
            "legal_col_3",
            "other_static_box",
        ):
            if reg.role.startswith("legal_col_"):
                col_idx = int(reg.role[-1]) - 1
                chunk = "\n".join(_LEGAL_TERMS_PARAS[col_idx * 10 : (col_idx + 1) * 10])
            else:
                chunk = " ".join(_LEGAL_CLAUSE_LINES)
            _emit_static_block(
                blank_lines,
                chunk,
                reg.box,
                page_width_pt,
                page_h_pt,
                carrier.caption_font,
                nom_fs=6.0 if blueprint.page_role == "cover_bl" else 5.2,
                min_fs=5.8 if blueprint.page_role == "cover_bl" else 4.4,
                color_rgb=(0.24, 0.24, 0.24),
                region_id=reg.region_id,
            )
            continue

        if reg.role == "cargo_header":
            if blueprint.cargo_plan is not None:
                _emit_table_header_row(
                    blank_lines,
                    rules,
                    blueprint.cargo_plan,
                    y1,
                    y2,
                    page_width_pt,
                    page_h_pt,
                    carrier.caption_bold_font,
                    caption_rgb,
                    border_weight,
                    stroke_rgb,
                    reg.region_id,
                    clip_x=(x1, x2),
                )
            continue

        if reg.role == "container_header":
            _emit_static_centered(
                blank_lines,
                _ROLE_CAPTIONS["container_header"],
                reg.box,
                page_width_pt,
                page_h_pt,
                carrier.caption_bold_font,
                max_fs=6.2,
                color_rgb=caption_rgb,
                region_id=reg.region_id,
            )
            continue

        # 3. Cargo Canvas body driven by exact unified `TableColumnPlan`!
        if reg.role == "cargo_canvas":
            fillable_total += 1
            plan = blueprint.cargo_plan
            # Only bind the page-wide cargo plan if its horizontal frame matches this box;
            # secondary narrow cargo_canvas cells must stay strictly inside their own [x1, x2].
            if plan is None or abs(plan.owner_x1 - x1) > 0.03 or abs(plan.owner_x2 - x2) > 0.03:
                plan = (
                    build_unified_table_column_plan("cargo", x1, x2, [0.22, 0.34, 0.74, 0.87])
                    if bw >= 0.45
                    else build_unified_table_column_plan("cargo", x1, x2, [])
                )
            # Emit body dividers strictly from `plan`
            for col in plan.columns[1:]:
                if col.body_divider_left and border_weight != "none":
                    rules.append(
                        VectorRule(
                            x1=col.x_left,
                            y1=y1,
                            x2=col.x_left,
                            y2=y2,
                            weight=border_weight,
                            color_rgb=stroke_rgb,
                        )
                    )
            populated_any = False
            fs_e = 6.6
            line_h = (fs_e * 1.24) / page_h_pt
            y_row = y1 + pad_y + 0.002
            for row_idx, crow in enumerate(shipment.cargo_rows):
                if y_row + line_h > y2 - pad_y:
                    break
                max_row_lines = 0
                for col in plan.columns:
                    val, is_atomic = _cargo_cell_value(col.semantic_function, crow)
                    if not val:
                        continue
                    cell_x1 = col.x_left + (plan.first_col_inset_norm if col.col_id == 0 else pad_x)
                    cell_x2 = col.x_right - pad_x
                    usable_w = max(0.0, (cell_x2 - cell_x1) * page_width_pt)
                    usable_h = max(0.0, (y2 - pad_y - y_row) * page_h_pt)
                    fit = fit_text_into_box(
                        val,
                        usable_w,
                        usable_h,
                        font_family=carrier.entry_font,
                        font_size_pt=fs_e,
                        min_font_size_pt=5.0,
                        atomic_tokens=is_atomic,
                    )
                    if fit.vertical_overflow:
                        vertical_overflows += 1
                    if fit.horizontal_overflow:
                        horizontal_overflows += 1
                    if fit.unbreakable_token_failed:
                        atomic_token_failures += 1
                    if fit.fit_ok:
                        populated_any = True
                        r_lh = (fit.used_font_size_pt * 1.24) / page_h_pt
                        max_row_lines = max(max_row_lines, len(fit.lines))
                        for li, ln in enumerate(fit.lines):
                            ly1 = y_row + li * r_lh
                            ly2 = min(y2 - pad_y, ly1 + (fit.used_font_size_pt * 1.02) / page_h_pt)
                            clerk_lines.append(
                                VectorTextLine(
                                    text=ln,
                                    x1=cell_x1,
                                    y1=ly1,
                                    x2=cell_x2,
                                    y2=ly2,
                                    font_family=carrier.entry_font,
                                    font_size_pt=fit.used_font_size_pt,
                                    align=col.align,
                                    color_rgb=entry_rgb,
                                    match_box_width_tz=False,
                                    explicit_tz_pct=fit.recommended_tz_pct,
                                    region_id=reg.region_id,
                                )
                            )
                        traces.append(
                            ExpectedFieldTrace(
                                region_id=f"{reg.region_id}_r{row_idx}_c{col.col_id}",
                                role=f"cargo_{col.semantic_function}",
                                expected_caption=col.title,
                                expected_value=val,
                                rendered_lines=fit.lines,
                                box=(
                                    cell_x1,
                                    y_row,
                                    cell_x2,
                                    y_row + max(1, len(fit.lines)) * r_lh,
                                ),
                                fit_result=fit,
                                is_equipment_id=(
                                    col.semantic_function in ("container_id", "marks_and_container")
                                ),
                            )
                        )
                y_row += max(1, max_row_lines) * line_h + 0.006
            if populated_any:
                fillable_populated += 1
            else:
                refused_too_small += 1
            continue

        # 4. Freight Monetary Grid driven by unified `TableColumnPlan`!
        if reg.region_id == freight_grid_id and blueprint.freight_plan is not None:
            fillable_total += 1
            fplan = blueprint.freight_plan
            hdr_h = min(bh * 0.26, 0.019)
            if hdr_h >= 0.008 and bh >= 0.026:
                _emit_table_header_row(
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
                    if col.body_divider_left and border_weight != "none":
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
                fy_cur = y1 + hdr_h + pad_y
                fs_fe = 6.0
                row_lh = (fs_fe * 1.24) / page_h_pt
                pop_fr = False
                for r_idx, frow in enumerate(shipment.freight_rows):
                    if fy_cur + (fs_fe * 0.85) / page_h_pt > y2 - pad_y:
                        break
                    for col in fplan.columns:
                        fval = _freight_cell_value(col.semantic_function, frow)
                        if not fval:
                            continue
                        cx1 = col.x_left + (
                            fplan.first_col_inset_norm if col.col_id == 0 else pad_x
                        )
                        cx2 = col.x_right - pad_x
                        uw = max(0.0, (cx2 - cx1) * page_width_pt)
                        uh = max(0.0, (y2 - pad_y - fy_cur) * page_h_pt)
                        ffit = fit_text_into_box(
                            fval,
                            uw,
                            uh,
                            font_family=carrier.entry_font,
                            font_size_pt=fs_fe,
                            min_font_size_pt=4.8,
                            atomic_tokens=(
                                col.semantic_function
                                in ("charge_code", "currency", "prepaid", "collect", "rate")
                            ),
                        )
                        if ffit.fit_ok and len(ffit.lines) == 1:
                            pop_fr = True
                            clerk_lines.append(
                                VectorTextLine(
                                    text=ffit.lines[0],
                                    x1=cx1,
                                    y1=fy_cur,
                                    x2=cx2,
                                    y2=min(
                                        y2 - pad_y,
                                        fy_cur + (ffit.used_font_size_pt * 1.02) / page_h_pt,
                                    ),
                                    font_family=carrier.entry_font,
                                    font_size_pt=ffit.used_font_size_pt,
                                    align=col.align,
                                    color_rgb=entry_rgb,
                                    match_box_width_tz=False,
                                    explicit_tz_pct=ffit.recommended_tz_pct,
                                    region_id=reg.region_id,
                                )
                            )
                            traces.append(
                                ExpectedFieldTrace(
                                    region_id=f"{reg.region_id}_f{r_idx}_c{col.col_id}",
                                    role=f"freight_{col.semantic_function}",
                                    expected_caption=col.title,
                                    expected_value=fval,
                                    rendered_lines=ffit.lines,
                                    box=(cx1, fy_cur, cx2, fy_cur + row_lh),
                                    fit_result=ffit,
                                )
                            )
                    fy_cur += row_lh
                if pop_fr:
                    fillable_populated += 1
                else:
                    refused_too_small += 1
            else:
                refused_too_small += 1
            continue

        # 5. Standard Field / Party Box with SINGLE-PADDING caption + entry capacity!
        caption_txt = _ROLE_CAPTIONS.get(reg.role)
        if reg.region_kind == "freight_list" and reg.role in ("freight_payable", "freight_charges"):
            caption_txt = f"{caption_txt}  PREPAID / COLLECT"
        has_caption = (
            caption_txt is not None
            and reg.static_chrome_kind != "none"
            and reg.caption_placement != "none"
        )

        # Subtract padding ONCE here!
        entry_x1 = x1 + pad_x
        entry_y1 = y1 + pad_y
        entry_x2 = x2 - pad_x
        entry_y2 = y2 - pad_y
        rendered_caption: str | None = None

        if has_caption and caption_txt is not None:
            box_h_pt = bh * page_h_pt
            box_w_pt = bw * page_width_pt
            used_beside = False
            if reg.caption_placement == "beside" and box_w_pt >= 90.0:
                fs_c = calibrate_font_size_pt(
                    min(box_h_pt * 0.60, reg.caption_h_norm * page_h_pt),
                    carrier.caption_font,
                    min_pt=4.6,
                    max_pt=6.4,
                )
                cap_nat_w = estimate_text_width_pt(caption_txt, carrier.caption_font, fs_c)
                raw_cap_w = min(box_w_pt * 0.48, cap_nat_w + 3.0)
                eff_tz_c = max(72.0, min(100.0, round(100.0 * raw_cap_w / max(cap_nat_w, 1.0), 1)))
                actual_cap_w_pt = cap_nat_w * (eff_tz_c / 100.0) + 1.5
                cap_h_pt = fs_c * 1.05
                if (
                    cap_h_pt + 2.0 * pad_y_pt <= box_h_pt
                    and (box_w_pt - actual_cap_w_pt - 4.0) >= 35.0
                ):
                    cap_x2 = x1 + pad_x + actual_cap_w_pt / page_width_pt
                    blank_lines.append(
                        VectorTextLine(
                            text=caption_txt,
                            x1=x1 + pad_x,
                            y1=y1 + pad_y,
                            x2=cap_x2,
                            y2=min(entry_y2, y1 + pad_y + cap_h_pt / page_h_pt),
                            font_family=carrier.caption_font,
                            font_size_pt=fs_c,
                            color_rgb=caption_rgb,
                            match_box_width_tz=False,
                            explicit_tz_pct=eff_tz_c,
                            region_id=reg.region_id,
                        )
                    )
                    entry_x1 = cap_x2 + (3.5 / page_width_pt)
                    rendered_caption = caption_txt
                    used_beside = True
            if not used_beside:
                # Compact optical caption height so tight real fields retain line-1 space.
                fs_c = max(4.6, min(6.2, box_h_pt * 0.28))
                cap_h_pt = fs_c * 0.95
                if box_h_pt >= cap_h_pt + 2.0 * pad_y_pt + 4.5 and box_w_pt >= 18.0:
                    cap_avail_w = max(1.0, (entry_x2 - entry_x1) * page_width_pt)
                    cap_nat_w = estimate_text_width_pt(caption_txt, carrier.caption_font, fs_c)
                    tz_c = min(100.0, 100.0 * cap_avail_w / max(cap_nat_w, 1.0))
                    # Shorten slash captions cleanly only if Tz would drop below 72%.
                    cap_draw = caption_txt
                    if tz_c < 72.0 and "/" in cap_draw:
                        cap_draw = cap_draw.split("/")[0].strip()
                        cap_nat_w = estimate_text_width_pt(cap_draw, carrier.caption_font, fs_c)
                        tz_c = min(100.0, 100.0 * cap_avail_w / max(cap_nat_w, 1.0))
                    if tz_c >= 65.0:
                        cap_y2 = y1 + pad_y + cap_h_pt / page_h_pt
                        blank_lines.append(
                            VectorTextLine(
                                text=cap_draw,
                                x1=entry_x1,
                                y1=y1 + pad_y,
                                x2=entry_x2,
                                y2=cap_y2,
                                font_family=carrier.caption_font,
                                font_size_pt=fs_c,
                                color_rgb=caption_rgb,
                                match_box_width_tz=False,
                                explicit_tz_pct=round(tz_c, 1),
                                region_id=reg.region_id,
                            )
                        )
                        entry_y1 = cap_y2 + (optical_cap_gap_pt / page_h_pt)
                        rendered_caption = cap_draw

        if reg.role in _STATIC_ONLY_ROLES:
            continue

        entry_txt = _region_entry_text(
            reg.role, shipment, blueprint.page_number, blueprint.total_pages
        )
        if entry_txt is None:
            continue

        fillable_total += 1
        usable_w_pt = max(0.0, (entry_x2 - entry_x1) * page_width_pt)
        usable_h_pt = max(0.0, (entry_y2 - entry_y1) * page_h_pt)
        is_party = reg.role in _PARTY_ROLES
        is_atomic = reg.role in ATOMIC_IDENTIFIER_ROLES
        nom_fs = 6.8 if is_party else 7.2
        entry_font = carrier.entry_bold_font if reg.role == "bl_number" else carrier.entry_font

        fit = fit_text_into_box(
            entry_txt,
            usable_w_pt,
            usable_h_pt,
            font_family=entry_font,
            font_size_pt=nom_fs,
            min_font_size_pt=4.8,
            min_tz_pct=76.0,
            atomic_tokens=is_atomic,
        )
        if fit.vertical_overflow:
            vertical_overflows += 1
        if fit.horizontal_overflow:
            horizontal_overflows += 1
        if fit.unbreakable_token_failed:
            atomic_token_failures += 1

        if not fit.fit_ok:
            refused_too_small += 1
            traces.append(
                ExpectedFieldTrace(
                    region_id=reg.region_id,
                    role=reg.role,
                    expected_caption=rendered_caption,
                    expected_value=entry_txt,
                    rendered_lines=(),
                    box=(entry_x1, entry_y1, entry_x2, entry_y2),
                    fit_result=fit,
                    is_bl_number=(reg.role == "bl_number"),
                )
            )
            continue

        fillable_populated += 1
        r_pitch = (fit.used_font_size_pt * 1.24) / page_h_pt
        r_glyph = (fit.used_font_size_pt * 0.95) / page_h_pt
        y_cur = entry_y1
        for li, ln in enumerate(fit.lines):
            ly2 = min(entry_y2, y_cur + r_glyph)
            clerk_lines.append(
                VectorTextLine(
                    text=ln,
                    x1=entry_x1,
                    y1=y_cur,
                    x2=entry_x2,
                    y2=ly2,
                    font_family=(carrier.entry_bold_font if (is_party and li == 0) else entry_font),
                    font_size_pt=fit.used_font_size_pt,
                    color_rgb=entry_rgb,
                    match_box_width_tz=False,
                    explicit_tz_pct=fit.recommended_tz_pct,
                    region_id=reg.region_id,
                )
            )
            y_cur += r_pitch

        traces.append(
            ExpectedFieldTrace(
                region_id=reg.region_id,
                role=reg.role,
                expected_caption=rendered_caption,
                expected_value=entry_txt,
                rendered_lines=fit.lines,
                box=(entry_x1, entry_y1, entry_x2, entry_y2),
                fit_result=fit,
                is_bl_number=(reg.role == "bl_number"),
            )
        )

    # 6. Explicit Margin Sidebars from `overlays[]` placed strictly outside `frame`!
    # At most one rotated notice per outer margin side (left/right) prevents self-overlap.
    sidebar_count = 0
    used_sidebar_sides: set[str] = set()
    for ov in blueprint.overlays:
        if ov.role == "margin_sidebar" and not carrier.is_unbranded and carrier.sidebar_notice:
            placed = _select_safe_sidebar_box(
                ov,
                blueprint.frame,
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
            # Verify transformed ink bounds do NOT touch frame or any existing text!
            ix1, iy1, ix2, iy2 = compute_text_line_ink_box_norm(line_sb, page_width_pt, page_h_pt)
            fx1, _fy1, fx2, _fy2 = blueprint.frame
            if (
                ix1 >= 0.0
                and iy1 >= 0.0
                and ix2 <= 1.0
                and iy2 <= 1.0
                and (ix2 <= fx1 + 1e-4 or ix1 >= fx2 - 1e-4)
            ):
                blank_lines.append(line_sb)
                used_sidebar_sides.add(placed_side)
                sidebar_count += 1

    # Audit carrier coherence across ALL emitted lines (must be 0!)
    other_brands = {c.short_brand for c in CARRIER_IDENTITIES if c.carrier_id != carrier.carrier_id}
    all_text = " ".join(ln.text for ln in (*blank_lines, *clerk_lines)).upper()
    carrier_contradictions = sum(1 for ob in other_brands if ob in all_text)

    blank_spec = VectorPageSpec(
        aspect_ratio=aspect,
        page_width_pt=page_width_pt,
        rects=tuple(rects),
        rules=tuple(rules),
        text_lines=tuple(blank_lines),
        page_role=blueprint.page_role,
    )
    filled_spec = VectorPageSpec(
        aspect_ratio=aspect,
        page_width_pt=page_width_pt,
        rects=tuple(rects),
        rules=tuple(rules),
        text_lines=tuple((*blank_lines, *clerk_lines)),
        page_role=blueprint.page_role,
    )

    if validate:
        validate_page_geometry(
            blank_spec, check_text_overlaps=True, check_horizontal_ink_bounds=True
        )
        validate_page_geometry(
            filled_spec, check_text_overlaps=True, check_horizontal_ink_bounds=True
        )

    return RenderedPageBundle(
        blank_spec=blank_spec,
        filled_spec=filled_spec,
        carrier=carrier,
        field_traces=tuple(traces),
        fillable_total=fillable_total,
        fillable_populated=fillable_populated,
        refused_too_small=refused_too_small,
        vertical_overflows=vertical_overflows,
        horizontal_overflows=horizontal_overflows,
        atomic_token_failures=atomic_token_failures,
        sidebar_count=sidebar_count,
        carrier_contradictions=carrier_contradictions,
        cargo_plan=blueprint.cargo_plan,
        freight_plan=blueprint.freight_plan,
    )


def _emit_table_header_row(
    blank_lines: list[VectorTextLine],
    rules: list[VectorRule],
    plan: TableColumnPlan,
    y1: float,
    y2: float,
    page_w_pt: float,
    page_h_pt: float,
    font_family: Any,
    text_rgb: tuple[float, float, float],
    border_weight: BorderWeight,
    stroke_rgb: tuple[float, float, float],
    region_id: str,
    *,
    title_overrides: Mapping[str, str] | None = None,
    nom_fs: float = 6.4,
    title_transform: Callable[[str], str] | None = None,
    clip_x: tuple[float, float] | None = None,
) -> dict[str, str]:
    """Return actual printed wording by role, including any compact form.

    Decisions about omitting body units must inspect the printed title. A requested
    unit can disappear if the longer wording does not fit the available space.
    """
    bh_pt = (y2 - y1) * page_h_pt
    pad_x = HEADER_SIDE_PADDING_PT / page_w_pt
    min_glyph = FIRST_LINE_GLYPH_RATIO * TABLE_MIN_FONT_PT + OPTICAL_CLEARANCE_PT
    pad_pt = min(HEADER_VERTICAL_PADDING_PT, max(0.0, (bh_pt - min_glyph) / 2))
    pad_y = pad_pt / page_h_pt
    usable_h = bh_pt - 2 * pad_pt
    emitted_titles: dict[str, str] = {}
    for col in plan.columns:
        raw_l = col.x_left
        raw_r = col.x_right
        if clip_x is not None:
            raw_l = max(raw_l, clip_x[0])
            raw_r = min(raw_r, clip_x[1])
            if raw_r <= raw_l + 1e-4:
                continue
        if (
            col.col_id > 0
            and col.header_divider_left
            and border_weight != "none"
            and (clip_x is None or (clip_x[0] + 1e-4 < col.x_left < clip_x[1] - 1e-4))
        ):
            rules.append(
                VectorRule(
                    x1=col.x_left,
                    y1=y1,
                    x2=col.x_left,
                    y2=y2,
                    weight=border_weight,
                    color_rgb=stroke_rgb,
                )
            )
        cx1 = raw_l + (
            plan.first_col_inset_norm
            if (col.col_id == 0 and (clip_x is None or abs(raw_l - col.x_left) <= 1e-4))
            else pad_x
        )
        cx2 = raw_r - pad_x
        col_title = (
            title_overrides.get(col.semantic_function, col.title)
            if title_overrides is not None
            else col.title
        )
        if title_transform is not None:
            col_title = title_transform(col_title)
        compact = title_transform(col.title) if title_transform is not None else col.title
        # The first column can have a substantial entry indent. Prefer it when the
        # title fits, but use the available heading width before abbreviating.
        candidates = [(col_title, cx1)]
        if cx1 > raw_l + pad_x:
            candidates.append((col_title, raw_l + pad_x))
        if col_title != compact:
            candidates.append((compact, min(cx1, raw_l + pad_x)))
        for title, cx1 in candidates:
            fit = fit_text_into_box(
                title,
                max(0.0, (cx2 - cx1) * page_w_pt),
                usable_h,
                font_family=font_family,
                font_size_pt=nom_fs,
                min_font_size_pt=TABLE_MIN_FONT_PT,
                min_tz_pct=HEADER_MIN_TZ,
                atomic_tokens=False,
            )
            if fit.fit_ok and fit.lines:
                break
        else:
            continue
        emitted_titles[col.semantic_function] = " ".join(fit.lines)
        r_pitch = (fit.used_font_size_pt * 1.16) / page_h_pt
        r_glyph = (fit.used_font_size_pt * 0.95) / page_h_pt
        y_cur = y1 + pad_y
        for ln in fit.lines:
            blank_lines.append(
                VectorTextLine(
                    text=ln,
                    x1=cx1,
                    y1=y_cur,
                    x2=cx2,
                    y2=min(y2 - pad_y, y_cur + r_glyph),
                    font_family=font_family,
                    font_size_pt=fit.used_font_size_pt,
                    align="center",
                    color_rgb=text_rgb,
                    match_box_width_tz=False,
                    explicit_tz_pct=fit.recommended_tz_pct,
                    region_id=region_id,
                )
            )
            y_cur += r_pitch
    return emitted_titles


def _emit_static_centered(
    blank_lines: list[VectorTextLine],
    text: str,
    box: BoxTuple,
    page_w_pt: float,
    page_h_pt: float,
    font_family: Any,
    *,
    max_fs: float,
    color_rgb: tuple[float, float, float],
    region_id: str,
) -> bool:
    x1, y1, x2, y2 = box
    px = 2.8 / page_w_pt
    py = 1.6 / page_h_pt
    uw = max(0.0, (x2 - x1 - 2.0 * px) * page_w_pt) * 0.94
    uh = max(0.0, (y2 - y1 - 2.0 * py) * page_h_pt)
    fit = fit_text_into_box(
        text,
        uw,
        uh,
        font_family=font_family,
        font_size_pt=min(max_fs, max(5.2, uh * 0.55)),
        min_font_size_pt=4.6,
        min_tz_pct=74.0,
        atomic_tokens=False,
    )
    if not fit.fit_ok or not fit.lines:
        return False
    r_pitch = (fit.used_font_size_pt * 1.18) / page_h_pt
    r_glyph = (fit.used_font_size_pt * 0.95) / page_h_pt
    total_h = r_glyph + max(0, len(fit.lines) - 1) * r_pitch
    y_cur = y1 + py + max(0.0, 0.5 * ((y2 - y1 - 2.0 * py) - total_h))
    for ln in fit.lines:
        blank_lines.append(
            VectorTextLine(
                text=ln,
                x1=x1 + px,
                y1=y_cur,
                x2=x2 - px,
                y2=min(y2 - py, y_cur + r_glyph),
                font_family=font_family,
                font_size_pt=fit.used_font_size_pt,
                align="center",
                color_rgb=color_rgb,
                match_box_width_tz=False,
                explicit_tz_pct=fit.recommended_tz_pct,
                region_id=region_id,
            )
        )
        y_cur += r_pitch
    return True


def _emit_static_block(
    blank_lines: list[VectorTextLine],
    text: str,
    box: BoxTuple,
    page_w_pt: float,
    page_h_pt: float,
    font_family: Any,
    *,
    nom_fs: float,
    min_fs: float,
    color_rgb: tuple[float, float, float],
    region_id: str,
) -> None:
    x1, y1, x2, y2 = box
    px = 2.8 / page_w_pt
    py = 1.6 / page_h_pt
    uw = max(0.0, (x2 - x1 - 2.0 * px) * page_w_pt) * 0.94
    uh = max(0.0, (y2 - y1 - 2.0 * py) * page_h_pt)
    if uw < 18.0 or uh < min_fs * 1.1:
        return
    fit = fit_text_into_box(
        text,
        uw,
        uh,
        font_family=font_family,
        font_size_pt=nom_fs,
        min_font_size_pt=min_fs,
        min_tz_pct=78.0,
        atomic_tokens=False,
    )
    if not fit.lines or fit.max_lines < 1:
        return

    def _fit_whole_units(raw_text: str, full_fit: CellFitResult) -> tuple[list[str], float, float]:
        """Pack only COMPLETE clauses/sentences that fit cleanly (no mid-sentence cuts!)."""
        if full_fit.fit_ok and len(full_fit.lines) <= full_fit.max_lines:
            ok_lines = [
                ln
                for ln in full_fit.lines
                if estimate_text_width_pt(ln, font_family, full_fit.used_font_size_pt)
                * (full_fit.recommended_tz_pct / 100.0)
                <= uw + 0.15
            ]
            if len(ok_lines) == len(full_fit.lines):
                return ok_lines, full_fit.used_font_size_pt, full_fit.recommended_tz_pct

        # Split into whole paragraphs/clauses first; if single paragraph, split on sentences.
        raw_paras = [p.strip() for p in raw_text.split("\n") if p.strip()]
        units: list[str] = []
        for p in raw_paras:
            if len(raw_paras) == 1:
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]
                units.extend(sents if len(sents) > 1 else [p])
            else:
                units.append(p)
        sep = "\n" if len(raw_paras) > 1 else " "

        best_lines: list[str] = []
        best_fs = full_fit.used_font_size_pt
        best_tz = full_fit.recommended_tz_pct
        chosen: list[str] = []
        for unit in units:
            cand_txt = sep.join((*chosen, unit))
            cf = fit_text_into_box(
                cand_txt,
                uw,
                uh,
                font_family=font_family,
                font_size_pt=nom_fs,
                min_font_size_pt=min_fs,
                min_tz_pct=78.0,
                atomic_tokens=False,
            )
            if (
                cf.fit_ok
                and len(cf.lines) <= cf.max_lines
                and all(
                    estimate_text_width_pt(ln, font_family, cf.used_font_size_pt)
                    * (cf.recommended_tz_pct / 100.0)
                    <= uw + 0.15
                    for ln in cf.lines
                )
            ):
                chosen.append(unit)
                best_lines = list(cf.lines)
                best_fs = cf.used_font_size_pt
                best_tz = cf.recommended_tz_pct
            elif chosen:
                break
        if best_lines:
            return best_lines, best_fs, best_tz
        # If first paragraph was too tall, try individual sentences inside it before giving up
        if len(raw_paras) > 1:
            for s in re.split(r"(?<=[.!?])\s+", raw_paras[0]):
                s_clean = s.strip()
                if not s_clean:
                    continue
                cf = fit_text_into_box(
                    s_clean,
                    uw,
                    uh,
                    font_family=font_family,
                    font_size_pt=nom_fs,
                    min_font_size_pt=min_fs,
                    min_tz_pct=78.0,
                    atomic_tokens=False,
                )
                if cf.fit_ok and len(cf.lines) <= cf.max_lines:
                    return list(cf.lines), cf.used_font_size_pt, cf.recommended_tz_pct
        return [], full_fit.used_font_size_pt, full_fit.recommended_tz_pct

    lines_to_draw, used_fs, used_tz = _fit_whole_units(text, fit)
    if not lines_to_draw:
        return
    r_pitch = (used_fs * 1.20) / page_h_pt
    r_glyph = (used_fs * 0.95) / page_h_pt
    y_cur = y1 + py
    for ln in lines_to_draw:
        if y_cur + r_glyph > y2 - py + 1e-4:
            break
        blank_lines.append(
            VectorTextLine(
                text=ln,
                x1=x1 + px,
                y1=y_cur,
                x2=x2 - px,
                y2=min(y2 - py, y_cur + r_glyph),
                font_family=font_family,
                font_size_pt=used_fs,
                align="left",
                color_rgb=color_rgb,
                match_box_width_tz=False,
                explicit_tz_pct=used_tz,
                region_id=region_id,
            )
        )
        y_cur += r_pitch


def build_packet_document_spec(
    bundles: Sequence[RenderedPageBundle],
    document_id: str,
    *,
    filled: bool = True,
) -> VectorDocumentSpec:
    """Wrap rendered pages into a multi-page `VectorDocumentSpec`."""
    return VectorDocumentSpec(
        document_id=document_id,
        pages=tuple(b.filled_spec if filled else b.blank_spec for b in bundles),
    )


__all__ = [
    "CARRIER_IDENTITIES",
    "ExpectedFieldTrace",
    "RenderPageBlueprint",
    "RenderRegionSpec",
    "RenderedPageBundle",
    "SyntheticCargoRow",
    "SyntheticFreightRow",
    "SyntheticShipment",
    "blueprint_from_compiled_record",
    "build_packet_document_spec",
    "build_unified_table_column_plan",
    "render_v8_page",
    "sample_carrier_identity",
    "sample_synthetic_shipment",
]
