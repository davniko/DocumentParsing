"""Preprinted carrier stationery, typed document editions and carrier-scoped selection.

The offline bank contains no shipment entries. Clerk binds an instrument and
its issue status before deciding which printed captions and notices fit.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic_core import from_json

from document_ocr.synthesis.flow_v8.repro import derive_sub_rng
from document_ocr.synthesis.flow_v8.schema import CarrierIdentity

CarrierTier = Literal["large_carrier", "nvocc", "regional", "boutique", "unbranded"]
AdminRefStyle = Literal["agent_code", "tariff_item", "shipment_ref", "office_tel", "none"]
CaptionCasing = Literal["upper", "title", "sentence"]

# Real-B/L-calibrated weighted caption pools: `(caption_text, relative_weight)`.
# Eliminates synthetic giveaways:
# - `CONSIGNEE` is ~82% plain (NOT 50% `CONSIGNEE (IF ORDER SO INDICATE)`!).
# - `PORT OF LOADING` / `PORT OF DISCHARGE` are ~88% canonical (NOT 50% `LOADING PORT`!).
# - `B/L NO.`, `BOOKING NO.` (incl. real `B/N`, `BKG NO.`), `NOTIFY PARTY`, and cargo
#   description headings span real maritime entropy instead of 2-3 canned strings.
_DEFAULT_WEIGHTED_ROLE_CAPTIONS: Mapping[str, tuple[tuple[str, float], ...]] = {
    "shipper": (
        ("SHIPPER", 0.34),
        ("SHIPPER / EXPORTER", 0.28),
        ("SHIPPER (COMPLETE NAME AND ADDRESS)", 0.14),
        ("EXPORTER", 0.10),
        ("EXPORTER / SHIPPER", 0.08),
        ("CONSIGNOR / SHIPPER", 0.06),
    ),
    "consignee": (
        ("CONSIGNEE", 0.62),
        ("CONSIGNEE (COMPLETE NAME AND ADDRESS)", 0.16),
        ("CONSIGNEE (NOT NEGOTIABLE UNLESS CONSIGNED TO ORDER)", 0.08),
        ("CONSIGNEE (IF 'ORDER' STATE NOTIFY PARTY)", 0.07),
        ("CONSIGNEE / RECEIVER", 0.07),
    ),
    "notify": (
        ("NOTIFY PARTY", 0.42),
        ("NOTIFY ADDRESS", 0.16),
        ("NOTIFY PARTY (COMPLETE NAME AND ADDRESS)", 0.14),
        ("NOTIFY", 0.10),
        ("1ST NOTIFY PARTY", 0.07),
        ("NOTIFY PARTY (NO CLAIM SHALL ATTACH FOR FAILURE TO NOTIFY)", 0.06),
        ("FIRST NOTIFY PARTY", 0.05),
    ),
    "also_notify": (
        ("ALSO NOTIFY PARTY", 0.44),
        ("2ND NOTIFY PARTY", 0.24),
        ("ALSO NOTIFY", 0.18),
        ("SECOND NOTIFY PARTY", 0.14),
    ),
    "forwarding_agent": (
        ("FORWARDING AGENT", 0.36),
        ("FORWARDING AGENT - REFERENCES", 0.26),
        ("FORWARDING AGENT / FMC NO.", 0.16),
        ("EXPORT AGENT / FORWARDER", 0.12),
        ("SHIPPER'S FORWARDING AGENT", 0.10),
    ),
    "delivery_agent": (
        ("FOR DELIVERY OF GOODS PLEASE APPLY TO", 0.16),
        ("DELIVERY AGENT", 0.14),
        ("DESTINATION AGENT", 0.12),
        ("AGENT AT PORT OF DISCHARGE", 0.12),
        ("PLEASE APPLY FOR DELIVERY TO", 0.10),
        ("CARGO RELEASE AGENT", 0.08),
        ("LOCAL DELIVERY AGENT", 0.08),
        ("INLAND / DESTINATION AGENT", 0.07),
        ("FOR RELEASE OF CARGO CONTACT", 0.07),
        ("DISCHARGE PORT AGENT", 0.06),
    ),
    "bl_number": (
        ("B/L NO.", 0.30),
        ("BILL OF LADING NO.", 0.22),
        ("B/L NUMBER", 0.12),
        ("DOCUMENT NO.", 0.10),
        ("TRANSPORT DOCUMENT NO.", 0.07),
        ("BILL OF LADING NUMBER", 0.07),
        ("MBL NO.", 0.06),
        ("B/L REF. NO.", 0.06),
    ),
    "bl_number_swb": (
        ("SEA WAYBILL NO.", 0.34),
        ("WAYBILL NO.", 0.24),
        ("SEA WAYBILL NUMBER", 0.16),
        ("DOCUMENT NO.", 0.14),
        ("TRANSPORT DOCUMENT NO.", 0.12),
    ),
    "booking_ref": (
        ("BOOKING NO.", 0.36),
        ("BOOKING NUMBER", 0.16),
        ("BKG NO.", 0.14),
        ("BOOKING REF.", 0.12),
        ("B/N", 0.10),
        ("CARRIER BOOKING NO.", 0.06),
        ("BOOKING REFERENCE", 0.06),
    ),
    "export_refs": (
        ("EXPORT REFERENCES", 0.44),
        ("SHIPPER'S REFERENCE", 0.22),
        ("EXPORTER'S REFERENCES", 0.14),
        ("SHIPPER'S / EXPORT REFERENCES", 0.10),
        ("REFERENCES", 0.10),
    ),
    "consignee_ref": (
        ("CONSIGNEE REFERENCE", 0.42),
        ("CUSTOMER REFERENCE", 0.26),
        ("IMPORTER'S REFERENCE", 0.18),
        ("ORDER / REF. NO.", 0.14),
    ),
    "service_contract": (
        ("SERVICE CONTRACT NO.", 0.40),
        ("SERVICE CONTRACT", 0.30),
        ("CONTRACT / TARIFF NO.", 0.18),
        ("RATE AGREEMENT NO.", 0.12),
    ),
    "scac_code": (
        ("SCAC", 0.52),
        ("SCAC CODE", 0.28),
        ("CARRIER CODE (SCAC)", 0.20),
    ),
    "other_ref_box": (
        ("EXPORT REFERENCES", 0.28),
        ("SHIPPER'S REFERENCE", 0.22),
        ("CARRIER REFERENCES", 0.18),
        ("FORWARDING REFERENCES", 0.16),
        ("REFERENCE NUMBERS", 0.16),
    ),
    "other_route_box": (
        ("ROUTING INSTRUCTIONS", 0.34),
        ("DOMESTIC ROUTING / EXPORT INSTRUCTIONS", 0.28),
        ("POINT AND COUNTRY OF ORIGIN", 0.20),
        ("INLAND ROUTING INSTRUCTIONS", 0.18),
    ),
    "pre_carriage": (
        ("PRE-CARRIAGE BY", 0.68),
        ("PRE-CARRIAGE", 0.20),
        ("FEEDER / PRE-CARRIAGE", 0.12),
    ),
    "place_receipt": (
        ("PLACE OF RECEIPT", 0.80),
        ("PLACE OF RECEIPT BY PRE-CARRIER", 0.14),
        ("RECEIPT PLACE", 0.06),
    ),
    "vessel_voyage": (
        ("VESSEL / VOYAGE NO.", 0.36),
        ("OCEAN VESSEL / VOYAGE", 0.34),
        ("OCEAN VESSEL / VOYAGE NO.", 0.18),
        ("VESSEL AND VOYAGE", 0.12),
    ),
    "vessel_only": (
        ("OCEAN VESSEL", 0.64),
        ("VESSEL", 0.24),
        ("INTENDED VESSEL", 0.12),
    ),
    "voyage_only": (
        ("VOYAGE NO.", 0.56),
        ("VOYAGE", 0.28),
        ("VOY. NO.", 0.16),
    ),
    "port_loading": (
        ("PORT OF LOADING", 0.88),
        ("PORT OF LOADING / EXPORT", 0.06),
        ("LOADING PORT", 0.06),
    ),
    "port_discharge": (
        ("PORT OF DISCHARGE", 0.88),
        ("PORT OF DISCHARGE / IMPORT", 0.06),
        ("DISCHARGE PORT", 0.06),
    ),
    "place_delivery": (
        ("PLACE OF DELIVERY", 0.80),
        ("PLACE OF DELIVERY BY ON-CARRIER", 0.14),
        ("DELIVERY PLACE", 0.06),
    ),
    "final_dest": (
        ("FINAL DESTINATION", 0.66),
        ("FINAL DESTINATION (FOR MERCHANT'S REFERENCE ONLY)", 0.22),
        ("ONWARD INLAND ROUTING", 0.12),
    ),
    "movement_or_service_type": (
        ("TYPE OF MOVEMENT", 0.26),
        ("SERVICE TYPE", 0.24),
        ("MOVEMENT", 0.18),
        ("TYPE OF MOVE", 0.16),
        ("TRAFFIC MODE", 0.16),
    ),
    "total_pkgs_or_ctrs_words": (
        ("TOTAL NUMBER OF CONTAINERS OR PACKAGES (IN WORDS)", 0.45),
        ("TOTAL PACKAGES / CONTAINERS (IN WORDS)", 0.35),
        ("TOTAL PACKAGES RECEIVED BY CARRIER", 0.20),
    ),
    "carrier_receipt": (
        ("CARRIER'S RECEIPT", 0.52),
        ("TOTAL CONTAINERS / PACKAGES RECEIVED", 0.28),
        ("RECEIPT OF GOODS", 0.20),
    ),
    "declared_value": (
        ("DECLARED VALUE", 0.55),
        ("SHIPPER'S DECLARED VALUE", 0.45),
    ),
    "freight_charges": (
        ("FREIGHT & CHARGES", 0.54),
        ("FREIGHT AND CHARGES", 0.26),
        ("OCEAN FREIGHT & CHARGES", 0.20),
    ),
    "freight_payable": (
        ("FREIGHT PAYABLE AT", 0.64),
        ("FREIGHT & CHARGES PAYABLE AT", 0.16),
        ("PLACE OF FREIGHT PAYMENT", 0.10),
        ("FREIGHT TO BE PAID AT", 0.10),
    ),
    "freight_totals": (
        ("TOTAL PREPAID / COLLECT", 0.55),
        ("TOTAL FREIGHT", 0.45),
    ),
    "num_originals": (
        ("NO. OF ORIGINAL B/L", 0.34),
        ("NUMBER OF ORIGINAL B/LS", 0.26),
        ("NO. OF ORIGINAL BILLS OF LADING", 0.22),
        ("ORIGINALS ISSUED", 0.18),
    ),
    "issue_place_date": (
        ("PLACE AND DATE OF ISSUE", 0.58),
        ("PLACE & DATE OF ISSUE", 0.26),
        ("ISSUED AT / DATE", 0.16),
    ),
    "place_of_issue": (
        ("PLACE OF ISSUE", 0.78),
        ("ISSUED AT", 0.22),
    ),
    "date_of_issue": (
        ("DATE OF ISSUE", 0.78),
        ("ISSUE DATE", 0.22),
    ),
    "sob_stamp": (
        ("SHIPPED ON BOARD", 0.46),
        ("LADEN ON BOARD", 0.24),
        ("ON BOARD DATE", 0.18),
        ("SHIPPED ON BOARD DATE", 0.12),
    ),
    "signature": (
        ("SIGNED FOR THE CARRIER", 0.24),
        ("SIGNATURE OF CARRIER OR AGENT", 0.20),
        ("SIGNED ON BEHALF OF CARRIER", 0.16),
        ("FOR AND ON BEHALF OF THE CARRIER", 0.14),
        ("AUTHORIZED SIGNATURE", 0.14),
        ("SIGNED BY THE CARRIER", 0.12),
    ),
    "page_number": (
        ("PAGE", 0.65),
        ("PAGE NO.", 0.35),
    ),
}

_CARGO_COLUMN_TITLE_POOLS: Mapping[str, tuple[str, ...]] = {
    "marks_and_container": (
        "CONTAINER NO. / SEAL NO.",
        "MARKS & NOS. / CONTAINER",
        "CONTAINER / SEAL",
        "MARKS AND NUMBERS",
    ),
    "container_id": ("CONTAINER NO.", "EQUIPMENT NO.", "CONTAINER"),
    "seal_number": ("SEAL NO.", "SEAL NUMBER", "SEAL"),
    "packages": (
        "NO. OF PKGS",
        "NO. OF PACKAGES",
        "NO. OF PKGS / CTRS",
        "PKGS",
        "PACKAGES",
    ),
    "hm_flag": ("HM", "DG", "HAZ"),
    "description": (
        "DESCRIPTION OF PACKAGES AND GOODS",
        "DESCRIPTION OF GOODS",
        "KIND OF PACKAGES; DESCRIPTION OF GOODS",
        "DESCRIPTION OF CARGO",
        "PARTICULARS FURNISHED BY SHIPPER",
    ),
    "marks_packages_description": (
        "MARKS, PACKAGES AND DESCRIPTION OF GOODS",
        "MARKS & NOS. / NO. OF PKGS / DESCRIPTION OF GOODS",
        "PARTICULARS FURNISHED BY SHIPPER",
    ),
    "gross_weight": ("GROSS WEIGHT", "GROSS WT.", "WEIGHT"),
    "tare_weight": ("TARE WEIGHT", "TARE WT.", "TARE"),
    "measurement": ("MEASUREMENT", "VOLUME", "MEAS."),
    "weight_and_measurement": ("GROSS WT / CBM", "WEIGHT / MEASUREMENT", "GROSS WEIGHT / MEAS."),
}

_FREIGHT_COLUMN_TITLE_POOLS: Mapping[str, tuple[str, ...]] = {
    "charge_code": ("CODE", "CHG CODE"),
    "charge_description": (
        "FREIGHT & CHARGES",
        "FREIGHT AND CHARGES",
        "CHARGE DESCRIPTION",
        "CHARGES",
    ),
    "basis_or_rate": ("RATE / BASIS", "REVENUE TONS / RATE", "BASIS / RATE"),
    "basis": ("BASIS", "REVENUE TONS", "PER", "UNIT"),
    "rate": ("RATE", "UNIT RATE", "TARIFF RATE"),
    "currency": ("CURR", "CURRENCY", "CCY"),
    "prepaid": ("PREPAID", "PREPAID AMT"),
    "collect": ("COLLECT", "COLLECT AMT"),
    "amount": ("AMOUNT", "TOTAL"),
}

# Authentic middle-band preprinted particulars/liability disclaimers present on ~25-45% of real B/Ls.
# Printed in neutral sentence/title case (raises realistic middle-band lowercase & alnum density
# WITHOUT inventing any extractable shipment facts!).
_MIDDLE_PARTICULARS_CLAUSES: tuple[str, ...] = (
    "Particulars above furnished by Shipper; Carrier not responsible for weight, measure, quality, or contents.",
    "Above particulars as declared by Shipper. Weight, measurement, marks, numbers, quantity, contents and value unknown to Carrier.",
    "Shipper's Load, Stow, Weight and Count. Carrier has no reasonable means of checking the contents of sealed containers.",
    "Particulars furnished by the Merchant. Carrier makes no representation as to the accuracy of marks, quantity, or weight.",
    "Details below declared by Shipper only; received in apparent good order and condition subject to tariff terms.",
    "Merchant's particulars - weight, measure, brand, contents, quality and value unknown to Carrier.",
)

# DocumentType-safe cover legal clauses (ZERO surrender contradiction on Sea Waybills!).
_COVER_LEGAL_BL_CLAUSES: tuple[str, ...] = (
    "RECEIVED by the Carrier from the Shipper in apparent good order and condition unless otherwise noted herein, the goods or containers said to contain the cargo to be transported subject to all terms on face and reverse. One original Bill of Lading duly endorsed must be surrendered in exchange for the goods or delivery order.",
    "IN WITNESS WHEREOF the Carrier or its authorized agent has signed the number of original Bills of Lading stated on the face hereof, all of this tenor and date, one of which being accomplished, the others to stand void.",
    "SHIPPED on board in apparent good order and condition for carriage from the Port of Loading to the Port of Discharge named herein. Surrender of one duly endorsed original Bill of Lading is required for release of cargo at destination.",
    "Received in apparent good order and condition for transportation on the terms and conditions printed on the face and reverse hereof, including Clause Paramount, Himalaya protection, and package limitation under applicable maritime law.",
)

_COVER_LEGAL_SWB_CLAUSES: tuple[str, ...] = (
    "RECEIVED by the Carrier from the Shipper in apparent good order and condition unless otherwise indicated herein, to be carried subject to the Carrier's standard Sea Waybill terms and conditions. This Sea Waybill is non-negotiable and delivery shall be made to the named Consignee upon proof of identity without surrender of a paper original.",
    "NON-NEGOTIABLE SEA WAYBILL issued subject to Carrier's published tariff and CMI Uniform Rules for Sea Waybills. The contract of carriage evidenced hereby is governed by the terms printed on the reverse and available on request from Carrier's offices.",
    "Shipped on board for carriage from Port of Loading to Port of Discharge under this non-negotiable Sea Waybill. Cargo will be released to the named Consignee or authorized representative upon verification of identity and settlement of charges.",
)

_MICRO_NOTICES_BL: tuple[str, ...] = (
    "Subject to all terms and conditions on the reverse hereof and in Carrier's applicable tariff.",
    "Jurisdiction, Hague-Visby limitation, and York-Antwerp General Average provisions apply.",
    "Particulars furnished by Shipper; Carrier not responsible for contents of sealed units.",
    "One duly endorsed original Bill of Lading must be surrendered against delivery of goods.",
)

_MICRO_NOTICES_SWB: tuple[str, ...] = (
    "Non-negotiable Sea Waybill subject to Carrier's standard terms and published tariff.",
    "Delivery to named Consignee upon proof of identity; no paper original surrender required.",
    "Jurisdiction, Hague-Visby limitation, and York-Antwerp General Average provisions apply.",
    "Particulars furnished by Shipper; Carrier not responsible for contents of sealed units.",
)


@dataclass(frozen=True, slots=True)
class CarrierStationeryProfile:
    """Immutable Layer 1C stationery specification shared across all pages of one B/L packet."""

    profile_id: str
    carrier_tier: CarrierTier
    caption_casing: CaptionCasing
    use_numbered_boxes: bool
    role_captions: Mapping[str, str]
    cargo_column_titles: Mapping[str, str]
    freight_column_titles: Mapping[str, str]
    middle_particulars_clause: str | None
    cover_legal_clauses: tuple[str, ...]
    micro_legal_notices: tuple[str, ...]
    admin_ref_style: AdminRefStyle
    provenance: str = "real_calibrated_default_v1"
    # Rich Layer 1C stationery extensions (all optional & backward-compatible):
    extra_cover_clauses: tuple[str, ...] = ()
    cargo_footer_clauses: tuple[str, ...] = ()
    multimodal_asterisk_footnote: str | None = None
    title_subtitle: str | None = None
    region_captions_by_id: Mapping[str, str] | None = None
    short_role_captions: Mapping[str, str] | None = None
    is_sea_waybill: bool = False
    preserve_exact_casing: bool = False

    def caption_for_role(
        self,
        role: str,
        fallback: str | None = None,
        *,
        region_id: str | None = None,
        compact: bool = False,
    ) -> str | None:
        if region_id is not None and self.region_captions_by_id is not None:
            reg_cap = self.region_captions_by_id.get(region_id)
            if reg_cap is not None:
                return reg_cap
        if compact and self.short_role_captions is not None:
            sh_cap = self.short_role_captions.get(role)
            if sh_cap is not None:
                return sh_cap
        return self.role_captions.get(role, fallback)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "carrier_tier": self.carrier_tier,
            "caption_casing": self.caption_casing,
            "use_numbered_boxes": self.use_numbered_boxes,
            "role_captions": dict(self.role_captions),
            "cargo_column_titles": dict(self.cargo_column_titles),
            "freight_column_titles": dict(self.freight_column_titles),
            "middle_particulars_clause": self.middle_particulars_clause,
            "cover_legal_clauses": list(self.cover_legal_clauses),
            "micro_legal_notices": list(self.micro_legal_notices),
            "admin_ref_style": self.admin_ref_style,
            "provenance": self.provenance,
            "extra_cover_clauses": list(self.extra_cover_clauses),
            "cargo_footer_clauses": list(self.cargo_footer_clauses),
            "multimodal_asterisk_footnote": self.multimodal_asterisk_footnote,
            "title_subtitle": self.title_subtitle,
            "region_captions_by_id": (
                dict(self.region_captions_by_id) if self.region_captions_by_id is not None else None
            ),
            "short_role_captions": (
                dict(self.short_role_captions) if self.short_role_captions is not None else None
            ),
            "is_sea_waybill": self.is_sea_waybill,
            "preserve_exact_casing": self.preserve_exact_casing,
        }


def _weighted_pick(pool: tuple[tuple[str, float], ...], rng: random.Random) -> str:
    texts = [t for t, _ in pool]
    weights = [w for _, w in pool]
    return rng.choices(texts, weights=weights, k=1)[0]


def _sample_admin_style(rng: random.Random) -> AdminRefStyle:
    styles: tuple[AdminRefStyle, ...] = (
        "agent_code",
        "tariff_item",
        "shipment_ref",
        "office_tel",
        "none",
    )
    return rng.choices(
        styles,
        weights=[0.22, 0.18, 0.22, 0.18, 0.20],
        k=1,
    )[0]


def sample_default_stationery_profile(
    seed: int,
    *,
    carrier: CarrierIdentity,
    form_style: str,
    is_sea_waybill: bool,
) -> CarrierStationeryProfile:
    """Sample a coherent, real-B/L-calibrated `CarrierStationeryProfile` using an isolated RNG."""
    rng = derive_sub_rng(seed, "layer1c_stationery", carrier.carrier_id, form_style)
    if carrier.is_unbranded:
        tier: CarrierTier = "unbranded"
    else:
        tiers: tuple[CarrierTier, ...] = ("large_carrier", "nvocc", "regional", "boutique")
        tier = rng.choices(
            tiers,
            weights=[0.42, 0.28, 0.18, 0.12],
            k=1,
        )[0]

    # Real B/Ls mix UPPER (~52%), Title Case (~34%), and Sentence case (~14%) captions.
    casings: tuple[CaptionCasing, ...] = ("upper", "title", "sentence")
    caption_casing: CaptionCasing = rng.choices(
        casings,
        weights=[0.52, 0.34, 0.14],
        k=1,
    )[0]
    # Real B/Ls print numbered box labels (`1. SHIPPER`, `2. CONSIGNEE`) on ~7% of forms.
    use_numbered_boxes = rng.random() < 0.07

    role_captions: dict[str, str] = {}
    for role, pool in _DEFAULT_WEIGHTED_ROLE_CAPTIONS.items():
        if role == "bl_number_swb":
            continue
        if role == "bl_number" and is_sea_waybill:
            role_captions[role] = _weighted_pick(
                _DEFAULT_WEIGHTED_ROLE_CAPTIONS["bl_number_swb"], rng
            )
        else:
            role_captions[role] = _weighted_pick(pool, rng)

    cargo_titles = {fn: rng.choice(titles) for fn, titles in _CARGO_COLUMN_TITLE_POOLS.items()}
    freight_titles = {fn: rng.choice(titles) for fn, titles in _FREIGHT_COLUMN_TITLE_POOLS.items()}

    # Authentic preprinted middle-band particulars disclaimer at real ~36% prevalence (25-45%).
    middle_clause = rng.choice(_MIDDLE_PARTICULARS_CLAUSES) if rng.random() < 0.36 else None

    cover_clauses = _COVER_LEGAL_SWB_CLAUSES if is_sea_waybill else _COVER_LEGAL_BL_CLAUSES
    micro_notices = _MICRO_NOTICES_SWB if is_sea_waybill else _MICRO_NOTICES_BL

    # Varied non-formulaic admin ref styles (kills `FILE NO.:` / `DOC REF:` / `SC-` giveaways!)
    admin_ref_style = _sample_admin_style(rng)

    return CarrierStationeryProfile(
        profile_id=f"def_{carrier.carrier_id}_{seed % 10000:04d}",
        carrier_tier=tier,
        caption_casing=caption_casing,
        use_numbered_boxes=use_numbered_boxes,
        role_captions=role_captions,
        cargo_column_titles=cargo_titles,
        freight_column_titles=freight_titles,
        middle_particulars_clause=middle_clause,
        cover_legal_clauses=cover_clauses,
        micro_legal_notices=micro_notices,
        admin_ref_style=admin_ref_style,
        is_sea_waybill=is_sea_waybill,
    )


def format_non_formulaic_admin_lines(
    profile: CarrierStationeryProfile,
    *,
    carrier: CarrierIdentity,
    rng: random.Random,
    slot_role: str,
) -> list[str]:
    """Generate realistic, non-formulaic maritime administrative reference lines (zero regex tells)."""
    if profile.admin_ref_style == "none":
        return []
    lines: list[str] = []
    labels = [profile.caption_for_role(slot_role, compact=short) for short in (False, True)]
    if not all(labels):
        raise ValueError(f"Missing administrative slot caption for {slot_role}")
    if slot_role == "service_contract":
        # A tariff or rate alone does not answer a contract-number prompt.
        # Both heading variants must support the proposed kind of entry.
        formats = []
        if all("CONTRACT" in str(label).upper() for label in labels):
            formats.append("contract")
        if all("TARIFF" in str(label).upper() for label in labels):
            formats.extend(("tariff_item", "fmc_tariff"))
        if all("RATE AGREEMENT" in str(label).upper() for label in labels):
            formats.append("rate")
        if not formats:
            return []
        contract_format = rng.choice(formats)
        if contract_format == "tariff_item":
            lines.append(f"TARIFF ITEM {rng.randint(10, 99)}.{rng.randint(100, 999)}")
        elif contract_format == "contract":
            lines.append(
                f"CONTRACT NO. {rng.choice(('AE', 'EU', 'AS', 'ME', 'TR'))}{rng.randint(240100, 989999)}"
            )
        elif contract_format == "rate":
            lines.append(f"RATE AGREEMENT {rng.randint(2024, 2026)}/{rng.randint(1000, 9999)}")
        else:
            lines.append(f"FMC TARIFF {rng.randint(100, 999)}-{rng.randint(1000, 9999)}")
        return lines

    if slot_role == "consignee_ref":
        fmt = rng.randrange(3)
        if fmt == 0:
            lines.append(f"PO {rng.randint(100000, 9999999)}")
        elif fmt == 1:
            lines.append(
                f"CUST. REF. {rng.choice(('IM', 'PO', 'CR', 'PR'))}{rng.randint(10000, 99999)}"
            )
        else:
            lines.append(f"REF. {rng.randint(24000, 99999)}/{rng.randint(1, 99):02d}")
        return lines

    if slot_role not in ("export_refs", "other_ref_box"):
        raise ValueError(f"Unsupported reference slot {slot_role}")
    # A named party's box cannot stand in for the issuing office. Never
    # insert an agent registration, phone or website as a shipment reference.
    owner = " ".join(str(label).upper() for label in labels)
    if (
        re.search(r"\b(?:SHIPPER|EXPORTER|FORWARDING|FWD)\b", owner)
        and profile.admin_ref_style != "shipment_ref"
    ):
        return []
    if profile.admin_ref_style == "agent_code":
        lines.append(
            f"AGENT REF. {rng.choice(('DXB', 'SHA', 'RTM', 'HAM', 'SIN', 'IST', 'JEA'))}-{rng.randint(10000, 99999)}"
        )
    elif profile.admin_ref_style == "tariff_item":
        lines.append(
            f"TARIFF REF. {rng.randint(100, 999)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"
        )
        if rng.random() < 0.40:
            lines.append(f"CARGO RECEIPT NO. {rng.randint(100000, 999999)}")
    elif profile.admin_ref_style == "shipment_ref":
        pref = rng.choice(("REF.", "S/O NO.", "JOB NO.", "E/R NO.", "MFT REF.", "SHP. REF."))
        lines.append(f"{pref} {rng.randint(240000, 999999)}")
        if rng.random() < 0.35:
            lines.append(f"REF. {rng.randint(10000, 99999)}/{rng.randint(1, 12):02d}")
    elif profile.admin_ref_style == "office_tel" and not carrier.is_unbranded:
        # The carrier's actual contact belongs to the corporate footer.
        lines.append(f"ISSUING OFFICE REF. {rng.randint(1000, 9999)}/{rng.randint(24, 26)}")
    return lines


# The form family is carrier-scoped. Different ERP jobs, layouts and spelling
# variants of the same legal name must not redraw it. Anonymous forms have no
# published issuer to recur, so they are independent per job.
def _identity(carrier: CarrierIdentity) -> str:
    name = " ".join(carrier.carrier_name.casefold().split())
    return name or carrier.carrier_id


_BILL_TYPE = re.compile(r"\b(?:BILLS?\s+OF\s+LADING|(?:M|H|F)?B(?:\(S\)|S)?\s*/?\s*LS?)\b", re.I)
_ISSUED_ORIGINAL = re.compile(r"\bORIGINALS?\b", re.I)
_REQUIRES_DOCUMENT = re.compile(
    r"\b(?:SURRENDER(?:ED|ING)?|ENDORSE(?:D|MENT)?|TO ORDER|OR ORDER|"
    r"(?:PRESENT(?:ING)?|PRODUC(?:E|ING)|PRESENTATION OF|PRODUCTION OF) "
    r"(?:(?:AN?|THE|THIS|ONE|DULY|PAPER|SIGNED|ENDORSED) )*"
    r"(?:ORIGINAL|SEA WAYBILL|WAYBILL|DOCUMENT)|"
    r"(?:ORIGINAL|DOCUMENT|WAYBILL) (?:MUST|SHALL) BE (?:PRODUCED|PRESENTED))\b",
    re.I,
)
_NO_PRESENTATION = re.compile(
    r"\b(?:WITHOUT (?:THE )?(?:SURRENDER(?:ING)?|PRESENTATION|PRESENTING|PRODUCTION)(?: OF)?|"
    r"NO (?:PAPER )?(?:ORIGINAL )?(?:SURRENDER|PRESENTATION)(?: IS)? REQUIRED|"
    r"(?:SURRENDER|PRESENTATION)(?: OF (?:AN? |THE |THIS )?(?:PAPER )?"
    r"(?:ORIGINAL|DOCUMENT|WAYBILL))?"
    r" (?:IS )?NOT REQUIRED)\b",
    re.I,
)


def requires_document(text: str) -> bool:
    """Distinguish surrender from ordinary non-surrender release instructions."""
    return bool(_REQUIRES_DOCUMENT.search(_NO_PRESENTATION.sub("", text)))


def stationery_for_document(
    profile: CarrierStationeryProfile, target: Mapping[str, Any]
) -> CarrierStationeryProfile:
    """Bind the physical edition. Never imply originals or a different instrument.

    A multimodal transport *document* can use a B/L-family layout, but not
    B/L wording. Zero-original bills cannot require surrender of a paper copy.
    """
    swb = target.get("documentType") == "SEA_WAYBILL"
    if profile.is_sea_waybill != swb:
        raise ValueError("Stationery document type does not match the shipment")
    mtd = target.get("documentType") == "MULTIMODAL_TRANSPORT_DOCUMENT"
    zero = target.get("numberOfOriginals") in (0, "0")
    if not (swb or mtd or zero):
        return profile

    def compatible(text: str) -> bool:
        return not (
            ((swb or mtd) and _BILL_TYPE.search(text))
            or ((swb or zero) and requires_document(text))
        )

    def clauses(pool: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(v for v in pool if compatible(v))

    def captions(mapping: Mapping[str, str], compact: bool) -> dict[str, str]:
        result = dict(mapping)
        for key, text in mapping.items():
            if compatible(text):
                continue
            if key == "num_originals":
                caption = "Originals Issued" if compact else "Number of Originals"
            elif key == "bl_number":
                caption = "Waybill No." if swb else "Document No."
            elif key == "consignee":
                caption = "Consignee"
            else:
                raise ValueError(f"Unresolved incompatible stationery caption: {key}")
            prefix = re.match(r"^\(?\d{1,2}[.)]\s+", text)
            result[key] = (prefix[0] if prefix else "") + (
                caption.upper() if text.isupper() else caption
            )
        return result

    subtitle = profile.title_subtitle
    if subtitle and (
        not compatible(subtitle) or ((zero or swb) and _ISSUED_ORIGINAL.search(subtitle))
    ):
        subtitle = None
    cover = clauses(profile.cover_legal_clauses)
    if not cover:
        raise ValueError("No compatible receipt clause for this stationery edition")

    def notice(text: str | None) -> str | None:
        if text and mtd:
            # Preserve the conditional combined-transport wording, naming the
            # instrument that actually appears at the top of this page.
            text = _BILL_TYPE.sub("Document", text)
        if text and not compatible(text):
            raise ValueError("Incompatible stationery notice")
        return text

    if any(not compatible(v) for v in (profile.region_captions_by_id or {}).values()):
        raise ValueError("Incompatible region override")
    return replace(
        profile,
        title_subtitle=subtitle,
        middle_particulars_clause=notice(profile.middle_particulars_clause),
        multimodal_asterisk_footnote=notice(profile.multimodal_asterisk_footnote),
        role_captions=captions(profile.role_captions, False),
        short_role_captions=(
            captions(profile.short_role_captions, True) if profile.short_role_captions else None
        ),
        cover_legal_clauses=cover,
        extra_cover_clauses=clauses(profile.extra_cover_clauses),
        cargo_footer_clauses=clauses(profile.cargo_footer_clauses),
        micro_legal_notices=clauses(profile.micro_legal_notices),
    )


def _stored_profile(obj: Mapping[str, Any]) -> CarrierStationeryProfile:
    """Decode persisted records without coercing e.g. 'false' into True."""
    for key in ("profile_id", "provenance"):
        if not isinstance(obj.get(key), str) or not obj[key].strip():
            raise ValueError(f"Invalid {key}")
    for key in ("use_numbered_boxes", "is_sea_waybill", "preserve_exact_casing"):
        if type(obj.get(key)) is not bool:
            raise ValueError(f"Invalid boolean {key}")
    for key, allowed in (
        ("carrier_tier", get_args(CarrierTier)),
        ("caption_casing", get_args(CaptionCasing)),
        ("admin_ref_style", get_args(AdminRefStyle)),
    ):
        if obj.get(key) not in allowed:
            raise ValueError(f"Invalid {key}")
    for key in ("title_subtitle", "middle_particulars_clause", "multimodal_asterisk_footnote"):
        if obj.get(key) is not None and not isinstance(obj[key], str):
            raise ValueError(f"Invalid optional text {key}")
    payload = dict(obj)
    for key in (
        "role_captions",
        "short_role_captions",
        "region_captions_by_id",
        "cargo_column_titles",
        "freight_column_titles",
    ):
        mapping = obj.get(key)
        if mapping is None and key in ("short_role_captions", "region_captions_by_id"):
            continue
        if (
            not isinstance(mapping, dict)
            or not mapping
            or not all(map(str.strip, mapping.values()))
        ):
            raise ValueError(f"Invalid caption map {key}")
    for key in (
        "cover_legal_clauses",
        "micro_legal_notices",
        "extra_cover_clauses",
        "cargo_footer_clauses",
    ):
        pool = obj.get(key)
        if not isinstance(pool, list) or not all(isinstance(t, str) and t.strip() for t in pool):
            raise ValueError(f"Invalid clause pool {key}")
        payload[key] = tuple(pool)
    return CarrierStationeryProfile(**payload)


class _IndexedBank(tuple[CarrierStationeryProfile, ...]):
    """Retain the public tuple API and index the immutable membership once."""

    def __init__(self, profiles: tuple[CarrierStationeryProfile, ...]) -> None:
        self.verified_sha256: str | None = None
        self.pools: dict[tuple[bool, bool], list[CarrierStationeryProfile]] = {}
        self.by_tier: dict[tuple[bool, str], list[CarrierStationeryProfile]] = {}
        for profile in sorted(self, key=lambda p: p.profile_id):
            self.by_tier.setdefault((profile.is_sea_waybill, profile.carrier_tier), []).append(
                profile
            )
            self.pools.setdefault(
                (profile.is_sea_waybill, profile.carrier_tier == "unbranded"), []
            ).append(profile)
        # Aggregate across both types to avoid using a rare SWB's sample
        # mix as a proxy for the tier of the issuing line.
        self.tiers = tuple(
            t
            for t in get_args(CarrierTier)
            if t != "unbranded" and all((swb, t) in self.by_tier for swb in (True, False))
        )
        self.tier_weights = tuple(
            sum(len(self.by_tier[swb, t]) for swb in (True, False)) for t in self.tiers
        )


def load_stationery_bank(path: Path) -> tuple[CarrierStationeryProfile, ...]:
    """Load exact ordered bank bytes, verifying the associated build receipt."""
    receipt = path.with_suffix(".manifest.json")
    manifest = json.loads(receipt.read_bytes()) if receipt.is_file() else None
    profiles = []
    ids: set[str] = set()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for i, raw in enumerate(stream, start=1):
            digest.update(raw)
            try:
                profile = _stored_profile(from_json(raw))
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                raise ValueError(f"Invalid stationery bank record {i}: {error}") from error
            if profile.profile_id in ids:
                raise ValueError(f"Duplicate stationery ID on line {i}")
            if profile.provenance.startswith("layer1c_arm2plus_v2") and (
                not manifest or manifest.get("schema_version") != profile.provenance
            ):
                raise ValueError("A production stationery bank requires its matching manifest")
            ids.add(profile.profile_id)
            profiles.append(profile)
    if manifest is not None and manifest.get("bank_sha256") != digest.hexdigest():
        raise ValueError("Bank checksum differs from its manifest")
    if not profiles:
        raise ValueError(f"Stationery bank {path} contained zero profiles")
    if manifest is not None and manifest.get("n_profiles") != len(profiles):
        raise ValueError("Bank length differs from its manifest")
    bank = _IndexedBank(tuple(profiles))
    if manifest is not None:
        bank.verified_sha256 = digest.hexdigest()
    return bank


def sample_from_stationery_bank(
    bank: tuple[CarrierStationeryProfile, ...],
    seed: int,
    *,
    carrier: CarrierIdentity,
    form_style: str,
    is_sea_waybill: bool,
) -> CarrierStationeryProfile:
    """Choose one stable edition per named carrier and instrument, irrespective of form style."""
    if not bank:
        raise ValueError("Stationery bank must be non-empty")
    index = bank if isinstance(bank, _IndexedBank) else _IndexedBank(bank)
    eligible = index.pools.get((is_sea_waybill, carrier.is_unbranded))
    if not eligible:
        raise ValueError(
            f"Stationery bank has zero profiles matching is_sea_waybill={is_sea_waybill}, "
            f"unbranded={carrier.is_unbranded}"
        )
    if not carrier.is_unbranded and index.tiers:
        tier = derive_sub_rng(0, "carrier_tier", _identity(carrier)).choices(
            index.tiers, weights=index.tier_weights, k=1
        )[0]
        eligible = index.by_tier[is_sea_waybill, tier]
    rng = (
        derive_sub_rng(seed, "anonymous_stationery", is_sea_waybill, form_style)
        if carrier.is_unbranded
        else derive_sub_rng(0, "carrier_stationery", _identity(carrier), is_sea_waybill)
    )
    return eligible[rng.randrange(len(eligible))]


__all__ = [
    "CaptionCasing",
    "CarrierStationeryProfile",
    "CarrierTier",
    "format_non_formulaic_admin_lines",
    "load_stationery_bank",
    "sample_default_stationery_profile",
    "sample_from_stationery_bank",
    "stationery_for_document",
]
