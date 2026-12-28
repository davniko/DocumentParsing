"""Coupled single-document LLM linguistic completion for donor-free R35 B/L synthesis.

Preserves 100% of Pillar-1 v22's deterministic structure (Flow macro-layouts, corridors,
NGA ports, GeoNames cities, ISO 6346 containers, seals, 3-axis packages, HS codes, PHMSA
DG records, weights, volumes, dates, typed partyIdentifiers, phones/faxes, and R35 schema
policy) while replacing repetitive procedural text leaves with coherent, Real-600-calibrated,
native-style commercial maritime language in ONE structured LLM call per document:

  1. Commercial `goodsItemDetails[0].description` grounded in HS6 + UKGT + regime + packaging
     and calibrated to Real-600's empirical length/style distribution (ultra-short -> multi-item).
  2. Industry-matched fictional parties (`shipper`, `consignee`, distinct `notifyParties`,
     `deliveryAgent`, `forwardingAgent`, `consolidator`) coupled directly to the cargo and
     corridor, with native local-language ASCII-transliterated street/district/postal addresses
     and company-matched contact names, emails, and websites.
  3. Coupled substantive `marksAndNumbers` (when `marks_mode == "substantive"`).
  4. Tightened Section 17.5 physical `handlingInstructions` (when requested).
  5. Fictional `transport.carrierName` (when branded), with synchronized carrier HQ/footer lines.

Fails loudly on API errors, malformed JSON, real-carrier/real-donor leakage, or R35 policy
violations after bounded retries (no silent fallbacks to procedural text).
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import random
import re
import time
import unicodedata
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from document_ocr.label_schemas.bill_of_lading import (
    _ADDRESS_CONTAMINATION,
    _CARGO_BOILERPLATE,
)
from document_ocr.label_schemas.bill_of_lading_r35 import order_r35_target
from document_ocr.synthesis.direct_layout.open_vocab_entities import (
    TRADING_COUNTRY_NAMES,
    sample_carrier_corporate_footer,
    sample_carrier_footer_contact,
    sample_carrier_hq_distractor,
    sample_carrier_local_office_distractor,
)
from document_ocr.synthesis.direct_layout.zone_mix import _EGYPT_CORRIDOR_RE, _detect_brands
from document_ocr.synthesis.evidence.plausibility import _production_after
from document_ocr.synthesis.vector_pdf.renderer import normalize_target_winansi

PROMPT_VERSION = "r35_llm_ling_v17"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_LLM_MODEL = "openai/gpt-6-luna"
DEFAULT_REASONING_EFFORT = "medium"

_REPO_ROOT = Path(__file__).resolve().parents[4]
_ENV_PATH = _REPO_ROOT / ".env"

_STRICT = ConfigDict(extra="forbid")

# Word-bounded real ocean carrier & major forwarder banlist (zero real-carrier leakage!)
_FORBIDDEN_BRAND_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bMAERSK\b",
        r"\bSEALAND\b",
        r"\bSAFMARINE\b",
        r"\bHAMBURG\s+SUD\b",
        r"\bMSC\b",
        r"\bMEDITERRANEAN\s+SHIPPING\b",
        r"\bCMA\s*CGM\b",
        r"\bAPL\b",
        r"\bANL\b",
        r"\bHAPAG[\s-]+LLOYD\b",
        r"\bCOSCO\b",
        r"\bOOCL\b",
        r"\bEVERGREEN\b",
        r"\bYANG\s+MING\b",
        r"\bOCEAN\s+NETWORK\s+EXPRESS\b",
        r"\bZIM\s+(?:INTEGRATED|LINES?|SHIPPING)\b",
        r"\bHMM\b",
        r"\bHYUNDAI\s+MERCHANT\b",
        r"\bWAN\s+HAI\b",
        r"\bPACIFIC\s+INTERNATIONAL\s+LINES\b",
        r"\bKUEHNE\b",
        r"\bDB\s+SCHENKER\b",
        r"\bSCHENKER\b",
        r"\bDHL\b",
        r"\bDSV\b",
        r"\bEXPEDITORS\b",
        r"\bBOLLORE\b",
        r"\bCEVA\b",
        r"\bDAMCO\b",
        r"\bPANALPINA\b",
        r"\bGEODIS\b",
        r"\bNIPPON\s+EXPRESS\b",
        r"\bKINTETSU\b",
        r"\bMAEU\b",
        r"\bMSCU\b",
        r"\bCMAU\b",
        r"\bHLXU\b",
        r"\bHLCU\b",
        r"\bCOSU\b",
        r"\bEMCU\b",
        r"\bEGLV\b",
        r"\bOOLU\b",
        r"\bYMLU\b",
        r"\bONEU\b",
        r"\bZIMU\b",
        r"\bHDMU\b",
        r"\bWHLU\b",
        r"\bPCIU\b",
    )
)

_PLACEHOLDER_RE = re.compile(
    r"\b(?:EXAMPLE\.(?:COM|ORG|NET)|TEST\.COM|ACME\b|JOHN\s+DOE|JANE\s+DOE|"
    r"LOREM\s+IPSUM|SAMPLE\s+COMPANY|DUMMY\s+CORP|XYZ\s+(?:CORP|LTD|TRADING)|FOOBAR)\b",
    re.IGNORECASE,
)

_DOUBLED_WORD_RE = re.compile(r"(?<![-\w])([A-Za-z]{3,})\s+\1(?![-\w])", re.IGNORECASE)

_V30_PER_UNIT_KG_ALLOW_RE = re.compile(
    r"\b(?:\d{1,3}(?:\.\d+)?|1000)\s*KGS?\s*(?:/\s*(?:BAG|BAGS|DRUM|DRUMS|CARTON|CARTONS|CTN|CTNS|"
    r"PAIL|PAILS|CAN|CANS|ROLL|ROLLS|COIL|COILS|IBC|IBCS|SACK|SACKS|TIN|TINS|PACK|PACKS|UNIT|EACH|PC|PCS)|"
    r"PER\s+(?:BAG|DRUM|CARTON|CTN|PAIL|IBC|SACK|ROLL|UNIT)|"
    r"(?:BAG|BAGS|DRUM|DRUMS|IBC|IBCS|PAIL|PAILS|SACK|SACKS|CARTON|CARTONS|CTN|CTNS|BOX|BOXES|CAN|CANS|TIN|TINS|BUCKET|BUCKETS)\b)",
    re.IGNORECASE,
)

_V30_SHIPMENT_WEIGHT_RE = re.compile(
    r"(?:\b(?:GROSS|NET|NETT|TOTAL)\s*(?:WT\.?|WEIGHT)?\s*[:=]?\s*\d[\d.,]*\s*(?:KGS?|KILOGRAMS?|MT|METRIC\s+TONS?|TONS?|LBS?|POUNDS?)\b|"
    r"\b\d[\d.,]*\s*(?:MT|METRIC\s+TONS?|CBM|M3|CU\.?\s*M)\b|"
    r"\b\d[\d.,]*\s*(?:KGS?|KILOGRAMS?|LBS?|POUNDS?)\b)",
    re.IGNORECASE,
)

_V30_GOODS_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "pkg_count_in_desc",
        re.compile(
            r"^\s*\d[\d,]*\s*(?:CARTONS?|CTNS?|PALLETS?|PLTS?|BAGS?|DRUMS?|BOXES?|CRATES?|PKGS?|PACKAGES?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hs_code_in_desc",
        re.compile(r"\bH\.?S\.?\s*(?:CODE|NO\.?)?\s*[:#-]?\s*\d{6,}\b", re.IGNORECASE),
    ),
    ("container_id_in_desc", re.compile(r"\b[A-Z]{4}\s?\d{7}\b")),
    (
        "freight_terms_in_desc",
        re.compile(r"\bFREIGHT\s+(?:PREPAID|COLLECT|PAYABLE)\b", re.IGNORECASE),
    ),
    (
        "cargo_header_in_desc",
        re.compile(
            r"^\s*(?:DESCRIPTION\s+OF\s+(?:PACKAGES\s+AND\s+)?GOODS|PARTICULARS\s+FURNISHED|CARGO\s+DESCRIPTION)\s*[:\-]?",
            re.IGNORECASE,
        ),
    ),
    (
        "temperature_in_desc",
        re.compile(
            r"(?:[+-]\s*\d+(?:\.\d+)?\s*°?\s*[CF]\b|"
            r"\b\d+(?:\.\d+)?\s*(?:°\s*[CF]|DEG\.?\s*[CF])\b|"
            r"\bSET\s*POINT\b|\bCELSIUS\b|\bFAHRENHEIT\b|\bTEMP(?:ERATURE)?\s*[:=@]?\s*[+-]?\d)",
            re.IGNORECASE,
        ),
    ),
)


def _has_shipment_weight_or_volume_leak(text: str) -> bool:
    """Block shipment gross/net weights & CBM/MT while allowing intrinsic per-unit pack specs (e.g. `25KG/BAG`, `1000 KG IBC`)."""
    cleaned = _V30_PER_UNIT_KG_ALLOW_RE.sub(" ", text)
    return bool(_V30_SHIPMENT_WEIGHT_RE.search(cleaned))

_ADDR_FORBIDDEN_RE = re.compile(
    r"(?:^\s*(?:ADD|ADDR|ADDRESS)\s*:|@|\bHTTPS?://|\bWWW\.|"
    r"\b(?:TEL|TELEPHONE|PHONE|MOB|MOBILE|FAX|E-?MAIL|WEB|WEBSITE)\s*[:.]|"
    r"\b(?:VAT|TRN|CNPJ|USCI|EORI|GSTIN|GST|IEC|TAX\s*ID|TAX\s*NO|TIN|EIN|ABN|CR\s*NO|ACID)\s*[:#.]|"
    r"\+\d{1,3}[\s-]\d{2,4}[\s-]\d{4,})",
    re.IGNORECASE,
)

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_WEBSITE_RE = re.compile(r"^(?:https?://)?(?:www\.)?[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?:/[^\s]*)?$", re.IGNORECASE)
_ISO_CTR_RE = re.compile(r"\b[A-Z]{4}\s?\d{7}\b")
_NO_MARKS_RE = re.compile(r"^(?:N/?M|N\.M\.|NO\s+MARKS?(?:\s+AND\s+NUMBERS?)?|NONE|N/?A|NIL)$", re.IGNORECASE)

_FORBIDDEN_HANDLING_RE = re.compile(
    r"(?:CELSIUS|FAHRENHEIT|°\s*[CF]\b|[+-]\s*\d+(?:\.\d+)?\s*°?\s*[CF]\b|"
    r"\b\d+(?:\.\d+)?\s*(?:°\s*[CF]|DEG\.?\s*[CF])\b|"
    r"\bTEMP(?:ERATURE)?\b|\bSET\s*POINT\b|\bDEMURRAGE\b|\bDETENTION\b|\bFREE\s+DAYS?\b|"
    r"\bDELIVERY\s+ORDER\b|\bFREIGHT\b|\bSURRENDER\b|\bVGM\b|\bCUSTOMS\b|\bORIGINAL\s+B/?L\b)",
    re.IGNORECASE,
)

_MARK_ORIGIN_RE = re.compile(r"\b(?:MADE\s+IN|ORIGIN(?:\s+OF)?|PRODUCT\s+OF)\b", re.IGNORECASE)

_CARRIER_AUTH_TOKEN_RE = re.compile(
    r"\b(?:LTD|LIMITED|A/S|A\.?S\.?|S\.?A\.?E\.?|S\.?A\.?S\.?|S\.?A\.?R\.?L\.?|S\.?A\.?O\.?G\.?|"
    r"S\.?A\.?|GMBH|KG|OHG|B\.?V\.?|N\.?V\.?|PTE|PT|INC|LLC|L\.L\.C\.|LLP|CORP|CORPORATION|"
    r"CO|S\.?R\.?L\.?|S\.?P\.?A\.?|S\.?L\.?U\.?|S\.?L\.?|AB|AG|PLC|W\.L\.L\.|K\.S\.C\.|B\.S\.C\.|"
    r"P\.?J\.?S\.?C\.?|SDN|BHD|OY|OYJ|AS|ASA|APS|K\.K\.|G\.K\.|C\.V\.|O\.O\.|D\.O\.O\.|D\.D\.|"
    r"S\.R\.O\.|LDA|LTDA|STI|JSC|FZE|FZCO|EST|DAC|IKE|TBK|EIRELI|SPA|LINES?|LINER|SHIPPING|"
    r"MARITIME|MARINE|OCEAN|SEAWAYS?|LOGISTICS|FREIGHT|FORWARDING|CARGO|TRANSPORT|EXPRESS|"
    r"NAVIGATION|NVOCC|INTERMODAL|CARRIERS?|AGENCY|PARTNERS|SERVICES|GROUP|HOLDINGS)\b",
    re.IGNORECASE,
)

_COUNTRY_ALIASES: dict[str, tuple[str, ...]] = {
    "AE": ("UNITED ARAB EMIRATES", "U.A.E.", "U.A.E", "UAE", "EMIRATES"),
    "GB": ("UNITED KINGDOM", "U.K.", "U.K", "UK", "GREAT BRITAIN", "ENGLAND", "SCOTLAND", "WALES"),
    "US": ("UNITED STATES", "U.S.A.", "U.S.A", "USA", "U.S."),
    "KR": ("SOUTH KOREA", "REPUBLIC OF KOREA", "KOREA"),
    "SA": ("SAUDI ARABIA", "K.S.A.", "KSA"),
    "CN": ("CHINA", "P.R. CHINA", "P.R.C.", "PRC"),
    "HK": ("HONG KONG", "HONG KONG SAR"),
    "TW": ("TAIWAN", "TAIWAN, R.O.C.", "R.O.C."),
    "NL": ("NETHERLANDS", "THE NETHERLANDS", "HOLLAND"),
    "TR": ("TURKEY", "TURKIYE"),
    "NZ": ("NEW ZEALAND", "N.Z."),
    "OM": ("OMAN", "SULTANATE OF OMAN"),
    "DE": ("GERMANY", "DEUTSCHLAND"),
    "ES": ("SPAIN", "ESPANA"),
    "IT": ("ITALY", "ITALIA"),
    "BR": ("BRAZIL", "BRASIL"),
    "MX": ("MEXICO",),
    "FR": ("FRANCE",),
    "JP": ("JAPAN",),
    "IN": ("INDIA",),
    "EG": ("EGYPT", "A.R.E."),
    "SG": ("SINGAPORE",),
    "ZA": ("SOUTH AFRICA", "R.S.A."),
}

_ALL_COUNTRY_NAMES_UPPER: frozenset[str] = frozenset(
    alias.upper()
    for cc, cname in TRADING_COUNTRY_NAMES.items()
    for alias in (cname, *_COUNTRY_ALIASES.get(cc, ()))
    if len(alias) >= 4
)

# Extra explicit ASCII transliterations for characters that NFKD does not decompose cleanly
_ASCII_CHAR_MAP = str.maketrans(
    {
        "ß": "ss",
        "ẞ": "SS",
        "\u0131": "i",
        "İ": "I",
        "ğ": "g",
        "Ğ": "G",
        "ş": "s",
        "Ş": "S",
        "ø": "o",
        "Ø": "O",
        "æ": "ae",
        "Æ": "AE",
        "œ": "oe",
        "Œ": "OE",
        "đ": "d",
        "Đ": "D",
        "ł": "l",
        "Ł": "L",
        "\u2019": "'",
        "\u2018": "'",
        "`": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
        "\u200b": "",
    }
)


_DRY_FROZEN_CONFLICT_RE = re.compile(
    r"\b(?:FROZEN|DEEP[\s-]?FROZEN|CHILLED|REFRIGERATED)\b",
    re.IGNORECASE,
)

# Specific package-type nouns that MUST NOT contradict `primaryPackageFamily` / `packageSummary`
# (kills Pass-4's #1 LLM semantic defect: 18.95% contradictory package nouns!).
_SPECIFIC_PKG_NOUN_FAMILIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("BAG", re.compile(r"\b(?:BAGS?|SACKS?)\b", re.I)),
    ("CARTON", re.compile(r"\b(?:CARTONS?|CTNS?)\b", re.I)),
    ("DRUM", re.compile(r"\b(?:DRUMS?|BARRELS?)\b", re.I)),
    ("PALLET", re.compile(r"\b(?:PALLETS?|PLTS?)\b", re.I)),
    ("BOX", re.compile(r"\b(?:BOXES?)\b", re.I)),
    ("CRATE", re.compile(r"\b(?:CRATES?)\b", re.I)),
    ("ROLL", re.compile(r"\b(?:ROLLS?)\b", re.I)),
    ("BALE", re.compile(r"\b(?:BALES?)\b", re.I)),
    ("BOTTLE", re.compile(r"\b(?:BOTTLES?)\b", re.I)),
    ("INTERMEDIATE_BULK_CONTAINER", re.compile(r"\b(?:IBCS?|IBC\s+TOTES?)\b", re.I)),
    ("COIL", re.compile(r"\b(?:COILS?)\b", re.I)),
    (
        "CAN",
        re.compile(
            r"\b(?:TINS|CANS|"
            r"TIN(?!\s*[-]?\s*(?:PLATED|COATED|ALLOY|FREE|SOLDER|OXIDE|INGOTS?|WIRE|SHEET|FOIL|BRONZE|STEEL|PLATE|LEAD|COPPER|NICKEL|ZINC))|"
            r"CAN(?!\s+(?:BE|WITHSTAND|HANDLE|SUPPORT|OPERATE|RUN|USE|FIT|SERVE|CARRY|HOLD|RESIST|ABSORB|PROVIDE|ENSURE|DELIVER|REACH|WORK)))\b",
            re.I,
        ),
    ),
    ("PAIL", re.compile(r"\b(?:PAILS?|BUCKETS?)\b", re.I)),
)

# Unauthorized packaging-material qualifiers that must NOT appear in goodsDescription unless
# authorized by the commodity concept or package summary (fixes D3 material hallucination!).
_UNAUTHORIZED_PKG_MATERIAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "PLASTIC_PACKAGING",
        re.compile(r"\b(?:PLASTIC|HDPE|LDPE|POLY|PP)\s+(?:BAGS?|DRUMS?|PAILS?|CRATES?|PALLETS?|BOXES?|CANS?|IBCS?)\b", re.I),
    ),
    (
        "WOODEN_PACKAGING",
        re.compile(r"\b(?:WOODEN|WOOD|TIMBER|PLYWOOD)\s+(?:CRATES?|BOXES?|CASES?|PALLETS?|DRUMS?|REELS?)\b", re.I),
    ),
    (
        "STEEL_METAL_PACKAGING",
        re.compile(r"\b(?:STEEL|IRON|METAL|GALVANIZED)\s+(?:DRUMS?|PAILS?|CANS?|CRATES?|CASES?|BOXES?|CYLINDERS?)\b", re.I),
    ),
    (
        "FIBER_CARDBOARD_PACKAGING",
        re.compile(r"\b(?:CARDBOARD|CORRUGATED|KRAFT|FIBRE|FIBER|PAPER)\s+(?:CARTONS?|BOXES?|DRUMS?|BAGS?|SACKS?|CASES?)\b", re.I),
    ),
)

_DIACRITIC_COUNTRY_CODES: frozenset[str] = frozenset(
    {"DE", "FR", "ES", "IT", "TR", "PT", "BR", "PL", "SE", "DK", "NO", "FI", "MX", "CL", "AR", "CO", "RO", "SI"}
)

_TYPO_PUNCT_MAP = str.maketrans(
    {
        "\u2019": "'",
        "\u2018": "'",
        "`": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
        "\u200b": "",
    }
)


def to_ocr_safe_latin(text: str) -> str:
    """Normalize smart punctuation while preserving authentic European/Turkish/LatAm Latin diacritics."""
    mapped = unicodedata.normalize("NFC", str(text).translate(_TYPO_PUNCT_MAP))
    cleaned_chars: list[str] = []
    for ch in mapped:
        if not ch.isprintable():
            continue
        cp = ord(ch)
        if 0x3000 <= cp <= 0x303F or 0xFF00 <= cp <= 0xFFEF:
            continue
        cat = unicodedata.category(ch)
        if cat.startswith("L") and "LATIN" not in unicodedata.name(ch, ""):
            continue
        cleaned_chars.append(ch)
    return " ".join("".join(cleaned_chars).split()).strip()


def to_ocr_safe_ascii(text: str) -> str:
    """Normalize Latin diacritics & typographic punctuation to clean single-line ASCII for PP-OCRv6."""
    mapped = str(text).translate(_ASCII_CHAR_MAP)
    decomposed = unicodedata.normalize("NFKD", mapped)
    ascii_only = decomposed.encode("ascii", "ignore").decode("ascii")
    return " ".join(ascii_only.split()).strip()


def load_openrouter_api_key() -> str:
    """Load `OPENROUTER_API_KEY` from environment or repo `.env`; fail loudly if missing."""
    env_val = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_val:
        return env_val
    if _ENV_PATH.exists():
        for line in _ENV_PATH.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("OPENROUTER_API_KEY="):
                val = s.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError("OPENROUTER_API_KEY not found in environment or .env")


# ---------------------------------------------------------------------------
# Strict Request & Response Schemas
# ---------------------------------------------------------------------------


class PartyLinguisticRequest(BaseModel):
    model_config = _STRICT

    role: Literal[
        "shipper",
        "consignee",
        "notify",
        "notify2",
        "deliveryAgent",
        "forwardingAgent",
        "consolidator",
    ]
    countryCode: str
    countryName: str
    city: str
    includeCountryInAddress: bool
    omitCountryStrictly: bool
    casingStyle: Literal["UPPER", "MIXED"]
    namingArchetype: Literal[
        "local_founder_surname",
        "regional_geography",
        "short_acronym_initials",
        "industry_compound",
        "traditional_heritage",
        "port_harbor_local",
        "modern_technical",
        "family_brothers_sons",
        "mena_for_trade",
    ] = "local_founder_surname"
    omitLegalSuffix: bool = False
    includeQuotedTradeAlias: bool = False
    nameLengthBucket: Literal["terse_short", "standard", "long_multiline"] = "standard"
    addressCasingStyle: Literal["UPPER", "MIXED"] = "UPPER"
    addressLengthBucket: Literal[
        "ultra_short_city", "short", "medium", "long_detailed", "very_long_complex"
    ] = "medium"
    addressTargetWords: str = "6-10 words"
    addressNotationStyle: Literal[
        "single_comma",
        "standard_comma",
        "no_comma_space",
        "colon_labeled",
        "slash_notation",
        "paren_postal",
    ] = "standard_comma"
    landmarkFirstUnnumbered: bool = False
    allowNativeDiacritics: bool = False
    includeBuildingOrFloor: bool = False
    includePoBox: bool = False
    poBoxNumberHint: int | None = None
    streetNumberHint: int | None = 42
    needContactName: bool
    contactNameStyle: Literal[
        "none", "bare_full_name", "titled_name", "single_or_initial", "dual_contact"
    ] = "none"
    emailCount: int = Field(ge=0, le=3)
    emailStyle: Literal["corporate", "freemail"]
    websiteCount: int = Field(ge=0, le=2)


class R35LinguisticRequest(BaseModel):
    model_config = _STRICT

    docSeed: int
    corridor: str
    shippedOnBoardDate: str | None = None
    originCountry: str
    originPort: str
    destinationCountry: str
    destinationPort: str
    hsCodes: list[str]
    ukgtConcept: str
    packageSummary: str
    primaryPackageFamily: str = "PACKAGE"
    regime: Literal["standard", "reefer", "dangerous_goods", "breakbulk"]
    reeferTempCelsius: float | None = None
    dangerousGoods: dict[str, str] | None = None
    descriptionStyle: Literal[
        "ultra_short",
        "concise_commercial",
        "spec_brand_grade",
        "multi_item_stacked",
        "dense_commercial_spec",
    ]
    descriptionTargetWords: str = "5-10 words"
    descriptionFormatArchetype: Literal[
        "bare_commodity_noun",
        "commercial_composition",
        "model_part_dimensions",
        "itemized_multiline_parts",
        "vehicle_or_machinery_spec",
        "bulk_chemical_lot_spec",
        "consumer_brand_sku_pack",
    ] = "commercial_composition"
    descriptionLineCount: int = Field(default=1, ge=1, le=5)
    descriptionPunctStyle: Literal["plain_space", "comma_delim", "slash_colon"] = "plain_space"
    descriptionCasing: Literal["UPPER", "MIXED"]
    includeQuoteOrInchSpec: bool
    includeSingleQuotedBrand: bool = False
    includeParentheticalQualifier: bool = False
    includeUnitSpec: bool = False
    includeIntrinsicPkg: bool = False
    embedOriginInDesc: bool = False
    parties: list[PartyLinguisticRequest]
    marksMode: Literal["none", "verbatim_nm", "substantive"]
    marksArchetype: Literal[
        "none",
        "single_brand_or_ref",
        "brand_dest_range",
        "industrial_po_lot",
        "batch_prod_exp_dates",
        "chassis_serial",
        "multi_line_export",
        "order_supplier_ref",
        "long_export_stencil",
        "multi_lot_pairs",
        "as_per_ref",
        "label_like_stencil",
    ] = "none"
    marksLineCount: int = Field(ge=0, le=8)
    marksUseComma: bool = False
    allowOriginMark: bool
    handlingCount: int = Field(ge=0, le=2)
    handlingArchetypes: list[str] = Field(default_factory=list)
    handlingCasing: Literal["UPPER", "MIXED"] = "UPPER"
    generateCarrierName: bool
    carrierWordBucket: Literal[
        "one_word_brand", "two_word_brand", "three_word", "four_plus_legal"
    ] = "four_plus_legal"
    carrierStartLetter: str = "N"
    carrierNamingStyle: Literal[
        "port_or_sea_geo",
        "founder_surname",
        "acronym_plus_line",
        "mythic_or_compass",
        "regional_merchant",
        "modern_compound",
    ] = "port_or_sea_geo"
    carrierTier: str
    carrierHqCity: str
    carrierHqCountry: str
    carrierCasing: Literal["UPPER", "MIXED"]
    carrierSubsidiaryDeliveryAgent: bool = False


class GeneratedPartyText(BaseModel):
    model_config = _STRICT

    role: Literal[
        "shipper",
        "consignee",
        "notify",
        "notify2",
        "deliveryAgent",
        "forwardingAgent",
        "consolidator",
    ]
    name: str
    addressLine: str
    contactName: str | None
    emailAddresses: list[str]
    websiteUrls: list[str]


class R35LinguisticOutput(BaseModel):
    model_config = _STRICT

    goodsDescriptionLines: list[str]
    carrierName: str | None
    parties: list[GeneratedPartyText]
    marksAndNumbers: list[str] | None
    handlingInstructions: list[str] | None

    @property
    def goodsDescription(self) -> str:
        return " ".join(s.strip() for s in self.goodsDescriptionLines if s.strip())


def _strict_output_json_schema() -> dict[str, Any]:
    """Build a provider-native strict JSON Schema (`additionalProperties: false`, all keys required)."""
    party_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["role", "name", "addressLine", "contactName", "emailAddresses", "websiteUrls"],
        "properties": {
            "role": {
                "type": "string",
                "enum": [
                    "shipper",
                    "consignee",
                    "notify",
                    "notify2",
                    "deliveryAgent",
                    "forwardingAgent",
                    "consolidator",
                ],
            },
            "name": {"type": "string"},
            "addressLine": {"type": "string"},
            "contactName": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "emailAddresses": {"type": "array", "items": {"type": "string"}},
            "websiteUrls": {"type": "array", "items": {"type": "string"}},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "goodsDescriptionLines",
            "carrierName",
            "parties",
            "marksAndNumbers",
            "handlingInstructions",
        ],
        "properties": {
            "goodsDescriptionLines": {"type": "array", "items": {"type": "string"}},
            "carrierName": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "parties": {"type": "array", "items": party_schema},
            "marksAndNumbers": {
                "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]
            },
            "handlingInstructions": {
                "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]
            },
        },
    }


SYSTEM_PROMPT = """You are a senior international maritime trade documentation author generating 100% ORIGINAL, FICTIONAL, commercial ocean Bill of Lading text for synthetic OCR/extraction training.

You receive ONE structured JSON shipment skeleton and MUST return ONE strictly valid JSON object with coherent, realistic, logically coupled commercial B/L text in this exact chain:

1. GOODS DESCRIPTION (`goodsDescriptionLines` — array of `descriptionLineCount` clean non-empty lines, 1 to 5):
   - Rewrite `ukgtConcept` + `hsCodes` into authentic real-world commercial B/L cargo wording (NOT customs tariff legalese like "men's or boys' ensembles of cotton", NOT cargo header captions like "DESCRIPTION OF GOODS:", and NOT wordy AI filler like "FOR COMMERCIAL DISTRIBUTION").
   - Hit BOTH `descriptionTargetWords` AND `descriptionFormatArchetype` strictly so the corpus spans authentic donor-free real-B/L granularity (from crisp 2-word nouns up to 40-word technical specifications!):
     * `ultra_short` (1 line, 8-26 chars, `2-4 words`): terse plain cargo noun phrase, NO commas or semicolons (e.g. `["CAPACITOR"]`, `["WOVEN FABRICS"]`, `["DRY PET FOOD"]`, `["SAWN TIMBER PINE"]`, `["COPPER CATHODES"]`).
     * `concise_commercial` (1 line, 22-68 chars, `4-10 words`): plain real-world B/L cargo wording (e.g. `["ELECTRICAL PARTS AND BLENDER PARTS AND MACHINES"]`, `["USED SPAREPARTS FOR CARS"]`, `["POLYPROPYLENE HOMOPOLYMER RESIN H110"]`).
     * `spec_brand_grade` (1-2 lines, total 48-150 chars, `8-22 words`): commercial cargo + realistic fictional part-no/model/dimensions/composition/VIN/serial/board-feet (e.g. `["POLYESTER TEXTURED YARN 75/34/1 TX NIM I SD", "150/48/1 TX NIM I SD"]`, `["COLD ROLLED STEEL SHEETS DC01 0.8MM X 1250MM"]`, `["KILN DRIED PINE TIMBER 2IN X 6IN X 12FT 22,400 BF"]`, `["USED EXCAVATOR MODEL 320D CHASSIS NO. CAT0320D8KLM14920"]`).
     * `multi_item_stacked` (2-4 lines, total 55-240 chars, `10-32 words`): 2-4 distinct closely related commercial items or part lines in the SAME HS chapter — ONE clean item per array element, NEVER join items with semicolons `;`. Example: `["HYDRAULIC CONTROL VALVE HV-420", "PRESSURE RELIEF CARTRIDGE PR-18", "NITRILE SEAL KIT SK-90/2"]`.
     * `dense_commercial_spec` (2-5 lines, total 145-440 chars, `22-58 words`): rich commercial B/L multi-line technical specification, model/lot/article breakdown, dimensions (`1200MM X 2400MM X 18MM`), VIN/serial/chassis numbers (for vehicles/machinery), and composition (real B/Ls regularly print 160-440 char technical specs!).
   - Follow `descriptionPunctStyle` strictly:
     * `plain_space`: space-separated words, NO commas, NO colons, NO semicolons.
     * `comma_delim`: natural comma-separated commercial phrasing (e.g. `DISTILLATES (PETROLEUM), HYDROTREATED HEAVY PARAFFINIC, BASE OIL N150`).
     * `slash_colon`: authentic maritime `/` or `:` notation (e.g. `SPEC: DC01 / THICKNESS: 0.8MM`, `ITEM: STAINLESS VALVES / TYPE 316L`).
   - AVOID overusing repetitive AI words (`GRADE`, `SERIES`, `INDUSTRIAL GRADE`, `HIGH QUALITY`, `COMMERCIAL USE`). Use varied realistic technical codes (`TYPE`, `ART.`, `REF`, `MODEL`, `SPEC`, `SIZE`, `DENIER`, `DIN`, `ASTM`, `ISO`, `LOT`, `BATCH`).
   - If `includeQuoteOrInchSpec` is true: include ONE inch dimension like `16"` or quoted fictional brand like `BRAND "KRONOS"`. Otherwise NEVER use `"` double quotes!
   - If `includeSingleQuotedBrand` is true: include ONE authentic single-quoted brand or grade tail at the end of `goodsDescriptionLines` (e.g. `'KRONOS' BRAND`, `'AL HAMD 'BRAND'`, `'ROYAL' GRADE`).
   - If `includeParentheticalQualifier` is true: include ONE authentic commercial/technical parenthetical qualifier inside `goodsDescriptionLines` (e.g., `PREPAINTED GALVANIZED STEEL COILS (PPGI)`, `DISTILLATES (PETROLEUM), HYDROTREATED HEAVY PARAFFINIC`, `MEDIUM DENSITY FIBREBOARD (MDF) TYPE E2`, `USED UNPACKED VEHICLE (S) EXCAVATOR MODEL 320D`, `MACHINE PARTS (INDUSTRIAL USAGE)`). Otherwise parentheses are optional.
   - PACKAGE & REGIME ZERO-CONTRADICTION RULES (CRITICAL):
     * If `regime` is NOT `reefer`: cargo MUST be ambient/dry — NEVER mention `FROZEN`, `DEEP-FROZEN`, `CHILLED`, or `REFRIGERATED`!
     * If `regime` is `reefer`: cargo MUST match `reeferTempCelsius` (frozen if <0C, chilled if >=0C) and MUST NOT mention temperature numbers or C/F units.
     * If `includeUnitSpec` is true: include realistic dimensions/size/model/per-unit specs (`0.8MM X 1250MM`, `24V 50HZ`, `500ML`, `691 PIECES`) WITHOUT inventing a package noun that contradicts `primaryPackageFamily` / `packageSummary`!
     * If `includeIntrinsicPkg` is true: ONLY reference packing nouns that MATCH `primaryPackageFamily` / `packageSummary` (e.g., if `primaryPackageFamily == "BAG"`, you may write `25KG BAGS`; if `DRUM`, write `200L DRUMS`; if `CARTON`, write `IN EXPORT CARTONS` — NEVER invent a packaging material like `STEEL DRUMS`, `WOODEN CRATES`, `PLASTIC BAGS`, or `CORRUGATED CARTONS` unless explicitly stated in `packageSummary`, and NEVER write `BAGS`/`DRUMS`/`CARTONS`/`BOTTLES`/`IBCS`/`BOXES`/`CRATES`/`PALLETS`/`ROLLS`/`TINS` when `primaryPackageFamily` is a different package type!). NEVER put the shipment's total package count at the start of line 0!
   - If `embedOriginInDesc` is true: MUST include an explicit origin phrase (`ORIGIN: <originCountry>` or `MADE IN <originCountry>` matching `originCountry` exactly!). If false, NEVER mention `MADE IN` / `ORIGIN` inside `goodsDescriptionLines`.
   - If `regime` is `dangerous_goods`, MUST incorporate the exact official `dangerousGoods.properShippingName` naturally as genuine industrial/chemical/hazmat cargo.
   - NEVER put shipment total gross/net weights ("12,000 KGS", "24 MT"), volumes ("32 CBM"), leading shipment total package counts ("500 CARTONS ..."), HS codes, container IDs, dates, or "FREIGHT PREPAID/COLLECT" inside `goodsDescriptionLines`.
   - Follow `descriptionCasing` (`UPPER` or `MIXED`).

2. COUPLED PARTIES (`parties`):
   - Return ONE object for EACH requested party in `parties`, matching exact `role` order and count.
   - LOGICAL COUPLING:
     * `shipper` produces/exports `goodsDescriptionLines` (in its own `countryName`/`city`, which may be a third-country trading hub distinct from `originCountry`!).
     * `consignee` imports/distributes/finances `goodsDescriptionLines` (in its own `countryName`/`city`).
     * `notify` / `notify2` is a customs broker, trade bank, affiliate, or receiving logistics firm in its country/city.
     * `deliveryAgent` / `forwardingAgent` / `consolidator` are realistic fictional shipping agencies, freight forwarders, or NVOCC consolidators in their respective country/city. If `carrierSubsidiaryDeliveryAgent` is true AND `carrierName` is generated, name `deliveryAgent` as that carrier's local destination shipping agency subsidiary (e.g., `<CarrierBrand> (<destCity> Agency)` or `<CarrierBrand> <destCountry> Shipping Agency S.A.E.` — still distinct from `carrierName`!).
   - NAMING DIVERSITY: Follow EACH party's OWN `namingArchetype`, `omitLegalSuffix`, `includeQuotedTradeAlias`, AND `nameLengthBucket` independently (NEVER repeat surname/stem words across shipper/consignee/notify/agents in the same B/L!):
     * `terse_short`: 8-20 chars authentic short commercial/trader/agency name (e.g. `ALFORSAN TRADING`, `KORA METALS LLC`, `NILE PORT AGENCY`, `HEINZ GMBH`, `SINOCHEM CORP`).
     * `standard`: 18-38 chars realistic company name.
     * `long_multiline`: 42-76 chars authentic multi-word legal name wrapping 2 lines (e.g. `AL FARASHA CO. FOR MANUFACTURE & PRINTING PACKAGING MATERIALS S.A.E.`, `PORT SAID MARITIME SERVICES CO. (NILE SHIPPING AGENCY)`).
     * If `namingArchetype` is `mena_for_trade`: emit an authentic Middle-Eastern / Egyptian commercial name using `FOR IMPORT AND EXPORT`, `FOR GENERAL IMPORT AND EXPORT`, `FOR TRADING`, `FOR GENERAL TRADING`, `FOR IMPORT & EXPORT`, or `FOR TRADING AND CONTRACTING` (e.g. `ELHADY FOR GENERAL IMPORT AND EXPORT`, `BAYT ELKHEBRA FOR TRADING`, `AL HAYAH FOR IMPORT AND EXPORT`, `DAR ALMANSOUR FOR TRADING & SUPPLIES`).
     * If `omitLegalSuffix` is `true`: OMIT corporate legal tails (`LLC`, `L.L.C.`, `LTD`, `LTD.`, `INC.`, `CORP.`, `GMBH`, `S.A.E.`, `CO., LTD.`, `PTE. LTD.`, `FZE`, `FZC`, `S.A.`, `B.V.`) so the name reads as a natural commercial trading entity (as printed on ~50% of real B/Ls!).
     * If `includeQuotedTradeAlias` is `true`: include ONE realistic quoted short brand/factory alias inside `name` (e.g. `KADRI TEKSTIL "BASPINAR" SAN. TIC.` or `DELTA METALS "ORION"`). Otherwise NEVER put `"` double quotes inside party `name`.
     STRICTLY AVOID repetitive AI clichés (`Meridian`, `Apex`, `Horizon`, `Crest`, `Nexus`, `Vanguard`, `Pinnacle`, `Stellar`, `Nova`, `Zenith`, `Global Solutions`, `Tideway`, `Tidewater`, `Coastal`, `Azure`, `Titan`, `Brothers`, `Exports` overuse, and overusing `TRADING` / `GENERAL TRADING` on unrelated manufacturers or exporters). When `omitLegalSuffix` is `false`, use authentic country-appropriate legal suffixes.
   - NATIVE-STYLE LOCAL `addressLine` (SINGLE LINE; if `allowNativeDiacritics` is true for EU/TR/LatAm parties, you may use authentic native Latin accents like `é, ü, ö, ä, ç, ş, ñ, á, ó` — otherwise plain ASCII Latin ONLY):
     * Follow BOTH `addressLengthBucket` AND `addressTargetWords` strictly:
       - `ultra_short_city` (`3-5 words`, 8-28 chars): compact city/free-zone/country ONLY (e.g. `JEBEL ALI, DUBAI, U.A.E.`, `HAMBURG, GERMANY`, `ALEXANDRIA, EGYPT`, `SHANGHAI, CHINA`).
       - `short` (`4-7 words`, 24-46 chars): simple street/landmark + city + optional country (NO bloated building/floor/zone).
       - `medium` (`7-11 words`, 46-78 chars): street/landmark + area/quarter + city + postal + optional country.
       - `long_detailed` (`11-17 words`, 78-114 chars): building/plot/landmark + street + quarter/zone + city + state/postal + optional country.
       - `very_long_complex` (`17-26 words`, 118-175 chars): full multi-clause commercial estate/tower/floor/plot/phase/sector/postal/governorate/country address as printed on dense real Asian/Middle-Eastern B/Ls.
     * AVOID repetitive AI address filler (`UNIT`, `SUITE`, `DISTRICT`, `INDUSTRIAL PARK` on every doc) — vary naturally with local conventions (`PLOT`, `ST.`, `RD.`, `AVE.`, `BLDG.`, `TOWER`, `FLOOR`, `PHASE`, `SECTOR`, `QUARTIER`, `STRASSE`, `VIA`, `CALLE`, `RUA`, `MAH.`, `CAD.`, `OSB`, `FREE ZONE`, `ESTATE`, `VILLAGE`, `CENTRAL AXIS`).
     * If `landmarkFirstUnnumbered` is `true`: DO NOT start `addressLine` with a house/street digit or `NO.` — begin directly with a named village, industrial zone, central axis, commercial estate, tower, or district landmark (e.g. `SANTIS VILLAGE, DAMANHOUR, BEHEIRA, EGYPT`, `THE SECOND CENTRAL AXIS, 6TH OF OCTOBER CITY, GIZA, EGYPT`, `JEBEL ALI FREE ZONE SOUTH, DUBAI, U.A.E.`, `GIDC ANKLESHWAR ESTATE, GUJARAT, INDIA`).
     * Otherwise, when `streetNumberHint` is provided, use `streetNumberHint` as your street/plot number (NEVER default to `NO. 88` or `NO. 18`!).
     * If `includeBuildingOrFloor` is true: include realistic building/tower/floor/plot/office. If false (especially on `short`/`medium`), keep it clean street-level WITHOUT building/floor/zone bloat!
     * If `includePoBox` is true: include `P.O. BOX <poBoxNumberHint>` naturally using the exact `poBoxNumberHint`. If false, DO NOT include `P.O. BOX`.
     * Follow `addressNotationStyle` organically (NEVER invent artificial `A - B - C - D` hyphen chains!), `casingStyle` (for `name`), and `addressCasingStyle` (for `addressLine`):
       - `single_comma`: EXACTLY 1 comma separating street/area from city/country (e.g. `14 HARBOUR ROAD HAMBURG, GERMANY` or `PLOT 22 AL QUOZ IND AREA 3, DUBAI U.A.E.`).
       - `standard_comma`: natural 2-3 comma-separated clauses (e.g. `NO. 42 JINQIAO ROAD, PUDONG, SHANGHAI, CHINA`).
       - `no_comma_space`: clean space-separated address with ZERO commas (e.g. `42 KRONENSTRASSE 40217 DUSSELDORF GERMANY`).
       - `colon_labeled`: authentic maritime `NO:` / `KAT:` / `BLDG:` / `PLOT NO:` / `STATE:` / `FLOOR:` colon notation (e.g. `ATATURK CAD. NO:21 KAT:3, IZMIR, TURKEY`, `PLOT NO:14, GIDC ESTATE, STATE: GUJARAT, INDIA`, `BLDG:4 JEBEL ALI FREE ZONE, DUBAI, U.A.E.`) — NEVER use `ADD:`, `TEL:`, `FAX:`, `VAT:`, or `EMAIL:`.
       - `slash_notation`: authentic slash notation such as floor/room/district/country (`2/F BLOCK B, KOWLOON, HONG KONG`, `ROOM 402/B INDUSTRIAL PARK, NINGBO, CHINA`, `47877 WILLICH/GERMANY`, `PLOT 14/2 MIDC, MUMBAI, INDIA`).
       - `paren_postal`: authentic parenthesized postal code or zone (`SUZHOU, JIANGSU (215026), CHINA`, `JEBEL ALI (SOUTH ZONE), DUBAI, U.A.E.`).
     * If `includeCountryInAddress` is true: MUST include `countryName` (or standard alias like `UAE`/`U.A.E.`/`USA`/`UK`/`KSA`); usually near the end, and ~10% of the time place a realistic `P.O. BOX ...`, postal code, or `(AE)`/`(EG)` AFTER `countryName` (e.g. `ALEXANDRIA, EGYPT P.O. BOX 85, 21111` or `GIZA, EGYPT (EG)`), or ~5% start with a parenthesized zone like `(FREE ZONE, JEBEL ALI) ...`.
     * If `omitCountryStrictly` is true: END with city/postal/state/governorate ONLY — NEVER mention ANY country name in `addressLine`.
     * NEVER repeat the party `name` inside `addressLine`. NEVER include `ADD:`, `ADDRESS:`, phone, fax, email, website, or tax/VAT/TRN/CNPJ/USCI/EORI/ACID numbers inside `addressLine`.
   - CONTACTS:
     * `contactName`: ONLY if `needContactName` is true, else `null`. Strictly follow `contactNameStyle`:
       - `bare_full_name`: culturally authentic fictional human name with NO title prefix (`MR.`/`MS.`/`MRS.`/`DR.` FORBIDDEN! e.g. `AHMED HASSAN`, `LI WEI`, `SARA AL MANSOORI`, `Klaus Weber`).
       - `titled_name`: title prefix + fictional human name (e.g. `MR. TARIK MANSOUR`, `Ms. Priya Nair`, `DR. HANS BECKER`).
       - `single_or_initial`: terse single name or initial+surname (e.g. `T. MANSOUR`, `FATIMA`, `M. CHEN`, `R. KOWALSKI`).
       - `dual_contact`: TWO distinct culturally authentic fictional human names joined by `"; "` (semicolon + space, <=64 chars total! e.g. `MAHMOUD EL KADY; AHMED ABOUGAZIA` or `Mr. Karim Nabil; Mr. Tarek Adel`).
     * `emailAddresses`: EXACTLY `emailCount` distinct realistic emails; `websiteUrls`: EXACTLY `websiteCount` realistic URLs. Never use `example.com`.

3. SHIPPING MARKS (`marksAndNumbers`):
   - If `marksMode` is `"none"` or `"verbatim_nm"`: return `null`.
   - If `marksMode` is `"substantive"`: return `marksLineCount` (1 to 8) concise single-line ASCII stencil items (prefer <=38 chars, strictly <=48 chars each so each array item stays on one visual OCR line without wrapping!) strictly matching `marksArchetype` and coupled to THIS document's consignee/cargo/destination:
     * `single_brand_or_ref` (1 line, 4-44 chars): full consignee short/brand name, product brand, `JEBEL ALI FREEZONE`, `ORDER 742815`, or `AS ADDRESSED`.
     * `brand_dest_range` (2-3 lines): brand/consignee + destination/carton range (`DUBAI 1-120` / `C/NO. 1-420`) + optional `MADE IN <originCountry>` (ONLY if `allowOriginMark` is true!).
     * `industrial_po_lot` (2-3 lines): consignee/brand + `PO NO: ...` + `LOT NO: ...` / `ITEM NO: ...`.
     * `batch_prod_exp_dates` (3 lines): `BATCH NO: ...`, `PROD DATE: DD/MM/YYYY`, `EXP DATE: DD/MM/YYYY` (CRITICAL: `PROD DATE` / `MFG DATE` MUST be strictly ON OR BEFORE `shippedOnBoardDate` — typically 1 to 10 months earlier — and `EXP DATE` strictly AFTER `shippedOnBoardDate`; optionally add `MADE IN <originCountry>` if `allowOriginMark` is true).
     * `chassis_serial` (1 line): `CHASSIS NO: <17-char fictional VIN>` or `SERIAL NO: <12-char serial>`.
     * `order_supplier_ref` (2-4 lines): consignee, `ORDER NO: ...`, `SUPPLIER: ...`, `MODEL: ...`.
     * `multi_line_export` (3-4 lines): consignee/brand, item/ref, destination city, `C/NO. 001-240` or `MADE IN <originCountry>` (if `allowOriginMark` is true).
     * `long_export_stencil` (5-7 lines): full authentic multi-line export case stencil (consignee, destination port, PO/order no., item/style code, lot/batch no., carton range `CARTON NOS: 01 TO 420` or `C/NO. 1-420`, and `MADE IN <originCountry>` if `allowOriginMark` is true).
     * `multi_lot_pairs` (6-8 lines): multi-lot industrial/coil/pallet stencil list (`LOT 1: ...`, `LOT 2: ...`, `COIL NO: ...`, destination, `MADE IN <originCountry>` if `allowOriginMark` is true).
     * `as_per_ref` (1 line): terse real-B/L mark reference (`AS PER APPENDIX`, `AS PER INVOICE`, `AS PER ATTACHED PAGE(S)`, or `AS PER PACKING LIST`).
     * `label_like_stencil` (2-3 lines): authentic label-heading stencil lines as separate JSON array strings (e.g. `["PRODUCT NAME", "LOT NO. A48291", "CARTON NOS: 01 TO 350"]` or `["ITEM NAME", "BATCH NO.", "PALLET NO. 1-20"]`).
   - If `marksUseComma` is true: naturally include a comma in at least one mark line (e.g. `DUBAI, U.A.E.` or `PO 45012, LOT 8`). Otherwise avoid commas in marks.
   - CRITICAL: If `allowOriginMark` is false, NEVER include "MADE IN", "ORIGIN", or `originCountry`. If `allowOriginMark` is true, you MUST include `MADE IN <originCountry>` or `ORIGIN: <originCountry>` (matching `originCountry` exactly!).
   - NEVER include container numbers, seal numbers, or "N/M" / "NO MARKS".

4. PHYSICAL HANDLING INSTRUCTIONS (`handlingInstructions`):
   - If `handlingCount` is 0: return `null`.
   - If `handlingCount` is 1 or 2: return EXACTLY `handlingCount` short physical UN/EDIFACT SG14 HAN directives strictly following each entry in `handlingArchetypes` (1-to-1 order, varied natural real B/L phrasing including crisp terse maritime codes AND full phrases, matching `handlingCasing`):
     * `stackability`: e.g. `UNSTACKABLE`, `NONSTACKABLE`, `NON STACKABLE`, `DO NOT STACK`, `DO NOT DOUBLE STACK`.
     * `on_deck_risk`: e.g. `Shipped on deck at shipper's sole risk`, `CARGO LOADED ON DECK`, `ON DECK AT SHIPPER'S RISK AND EXPENSE`.
     * `reefer_vent_open`: e.g. `VENT 15`, `VENT.: 20 CBM/H`, `VENTILATION: 25 CBM/HR`, `VENTILATION 25% OPEN`, `FRESH AIR VENT 15% OPEN`.
     * `reefer_vent_closed`: e.g. `VENTILATION CLOSED`, `WITH DESIGNATED VENTILATION CLOSED`, `VENTS CLOSED`, `VENT: CLOSED`.
     * `reefer_humidity`: e.g. `HUMIDITY 85%`, `HUMIDITY: 80% MAX`, `DEHUMIDIFICATION: 65% RH`, `HUMIDITY 75% RH`.
     * `cold_clean_storage`: e.g. `SHOULD BE STORED IN A COLD & CLEAN PLACE`, `STORE IN COOL AND DRY PLACE`, `COLD TREATMENT PROTOCOL APPLIED`.
     * `moisture_dry`: e.g. `KEEP DRY`, `PROTECT FROM MOISTURE`, `STORE IN DRY PLACE`.
     * `under_deck_or_hold`: e.g. `STOWAGE: HOLD NOS. 2, 3, 5.`, `STOW UNDER DECK`, `STOWED INTO HOLDS NO. 1 AND 2`, `UNDER DECK STOWAGE ONLY`.
     * `stowage_imdg`: e.g. `STOWAGE:A`, `STOWAGE CATEGORY A`, `STOWAGE CATEGORY B - CLEAR OF LIVING QUARTERS`, `IMDG SEGREGATION GROUP - ALKALIS`, `EmS F-A, S-B`, `STOW AWAY FROM HEAT SOURCES`.
     * `care_orientation`: e.g. `FRAGILE - HANDLE WITH CARE`, `THIS SIDE UP`, `NO HOOKS`.
   - NEVER mention temperature numbers, C/F, TEMP, or SETPOINT! NEVER include legal/commercial clauses (no demurrage, detention, free days, delivery order, freight, VGM, customs, surrender).

5. FICTIONAL CARRIER NAME (`carrierName`):
   - If `generateCarrierName` is false: return `null`.
   - If true: invent a 100% FICTIONAL maritime carrier/NVOCC/forwarder name starting with `carrierStartLetter`, using `carrierNamingStyle`, and strictly matching `carrierWordBucket`:
     * `one_word_brand`: EXACTLY 1 word brand name (5-18 chars, NO legal suffix required, e.g. `NAVARRO`, `SKANDIA`, `MARELIS`, `KHALIJSHIP`, `BOREALIS`, `CORVUS`).
     * `two_word_brand`: EXACTLY 2 words (8-28 chars, e.g. `SIDRA LINE`, `KORA MARITIME`, `SOLARIS A/S`, `NORDIC LLOYD`, `VELA LINES`, `ORION CARGO`).
     * `three_word`: 3 words with maritime/legal token (e.g. `Hanseatic Sea Lines`, `LEVANT CONTAINER LINE`, `PACIFICA SHIPPING LTD`).
     * `four_plus_legal`: 4-6 words with authentic legal suffix matching `carrierTier` and `carrierHqCountry` (e.g. `Rheinland Container Shipping GmbH`, `AL BADA MARITIME TRANSPORT L.L.C.`).
   - Follow `carrierCasing` (`UPPER` or `MIXED`). AVOID overusing the word `MARITIME` or `SEA` on every carrier (use diverse realistic words: `LINE`, `LINES`, `SHIPPING`, `NAVIGATION`, `CONTAINER`, `CARGO`, `LOGISTICS`, `FREIGHT`, `TRANSPORT`, `LLOYD`, `SCHIFFAHRT`, `DENIZCILIK`, `NAVIERA`). NEVER reuse cliché stems (`Tide*`, `Coastal*`, `Meridian`, `Apex`, `Horizon`, `Crest`, `Nexus`, `Vanguard`, `Pinnacle`, `Stellar`, `Nova`, `Zenith`, `Azure`, `Titan`).

HARD ZERO-TOLERANCE RULES:
- Use clean Latin characters ONLY (plain ASCII everywhere EXCEPT European/Turkish/LatAm party names/addresses where `allowNativeDiacritics=true`, which may include authentic Latin accents `é, ü, ö, ä, ç, ş, ñ, á, ó`). NEVER emit CJK/Arabic/Cyrillic script or full-width punctuation!
- NEVER mention ANY real ocean carrier or global forwarder (no Maersk, MSC, CMA CGM, Hapag-Lloyd, COSCO, Evergreen, OOCL, ONE, Yang Ming, ZIM, HMM, Wan Hai, PIL, DHL, DSV, Kuehne+Nagel, Schenker, Expeditors, Bollore, CEVA, Sealand, APL, Bahri, Hamburg Sud, Medkon).
- NEVER mention Egypt, Cairo, Alexandria, Port Said, or ACID anywhere if `corridor != "egypt_acid"` and no party/origin/destination is Egypt.
- Output ONLY strict JSON matching the schema."""


# ---------------------------------------------------------------------------
# Skeleton Builder, Validator, and Applier
# ---------------------------------------------------------------------------


def _format_pkg_context(goods_item: Mapping[str, Any]) -> str:
    rows = goods_item.get("numberAndTypeOfPackages") or []
    parts: list[str] = []
    for pk in rows:
        qty = pk.get("packageQuantity")
        fam = pk.get("typeOfPackages") if pk.get("packageFamily") == "OTHER_PACKAGE_TYPE" else pk.get("packageFamily")
        mat = pk.get("packageMaterial")
        quals = pk.get("packageQualifiers") or []
        desc = " ".join(str(x) for x in (*quals, mat, fam) if x)
        parts.append(f"{qty} {desc}".strip() if qty is not None else desc)
    return " + ".join(parts) or "1 PACKAGE"


def build_linguistic_request(
    doc_seed: int,
    scenario: Mapping[str, Any],
    render_meta: Mapping[str, Any],
) -> R35LinguisticRequest:
    """Build a deterministic, strictly coupled LLM linguistic request from a sampled R35 scenario."""
    ctx = render_meta.get("linguistic_context")
    if not isinstance(ctx, Mapping):
        raise ValueError(
            "render_meta is missing 'linguistic_context'; regenerate scenario via sample_r35_document_spec"
        )
    rng = random.Random(doc_seed ^ 0x4C494E47)
    tgt = scenario["target"]
    pts = tgt.get("parties") or {}
    goods = (tgt.get("goodsItemDetails") or [{}])[0]
    p_meta_all: Mapping[str, Mapping[str, Any]] = ctx.get("party_meta") or {}

    # v31 donor-free granularity blueprint calibrated directly to REAL-749 word-count quantiles
    # (<=4w: 46%, 5-10w: 36%, 11-25w: 15%, >25w: 3%; specs/dims/VIN ~20%)!
    if ctx.get("is_dg"):
        desc_style: Literal[
            "ultra_short",
            "concise_commercial",
            "spec_brand_grade",
            "multi_item_stacked",
            "dense_commercial_spec",
        ] = rng.choices(
            ["concise_commercial", "spec_brand_grade", "dense_commercial_spec"],
            weights=[0.42, 0.38, 0.20],
            k=1,
        )[0]
    elif len(ctx.get("hs_codes") or []) >= 3:
        desc_style = rng.choices(
            ["multi_item_stacked", "dense_commercial_spec", "spec_brand_grade"],
            weights=[0.55, 0.25, 0.20],
            k=1,
        )[0]
    else:
        desc_style = rng.choices(
            [
                "ultra_short",
                "concise_commercial",
                "spec_brand_grade",
                "multi_item_stacked",
                "dense_commercial_spec",
            ],
            weights=[0.28, 0.30, 0.20, 0.12, 0.10],
            k=1,
        )[0]
    desc_target_words = {
        "ultra_short": "2-4 words",
        "concise_commercial": "4-10 words",
        "spec_brand_grade": "8-20 words",
        "multi_item_stacked": "10-28 words",
        "dense_commercial_spec": "22-52 words",
    }[desc_style]
    desc_format_arch: Literal[
        "bare_commodity_noun",
        "commercial_composition",
        "model_part_dimensions",
        "itemized_multiline_parts",
        "vehicle_or_machinery_spec",
        "bulk_chemical_lot_spec",
        "consumer_brand_sku_pack",
    ] = {
        "ultra_short": "bare_commodity_noun",
        "concise_commercial": rng.choices(
            ["commercial_composition", "consumer_brand_sku_pack", "bare_commodity_noun"],
            weights=[0.62, 0.22, 0.16],
            k=1,
        )[0],
        "spec_brand_grade": rng.choices(
            ["model_part_dimensions", "bulk_chemical_lot_spec", "vehicle_or_machinery_spec", "consumer_brand_sku_pack"],
            weights=[0.42, 0.26, 0.18, 0.14],
            k=1,
        )[0],
        "multi_item_stacked": "itemized_multiline_parts",
        "dense_commercial_spec": rng.choices(
            ["model_part_dimensions", "vehicle_or_machinery_spec", "bulk_chemical_lot_spec", "itemized_multiline_parts"],
            weights=[0.35, 0.25, 0.25, 0.15],
            k=1,
        )[0],
    }[desc_style]
    desc_line_count = {
        "ultra_short": 1,
        "concise_commercial": 1,
        "spec_brand_grade": rng.choices([1, 2], weights=[0.45, 0.55], k=1)[0],
        "multi_item_stacked": rng.choices([2, 3, 4], weights=[0.48, 0.36, 0.16], k=1)[0],
        "dense_commercial_spec": rng.choices([2, 3, 4, 5], weights=[0.28, 0.38, 0.22, 0.12], k=1)[0],
    }[desc_style]
    desc_punct_style: Literal["plain_space", "comma_delim", "slash_colon"] = (
        "plain_space"
        if desc_style == "ultra_short"
        else rng.choices(["plain_space", "comma_delim", "slash_colon"], weights=[0.62, 0.20, 0.18], k=1)[0]
    )
    desc_casing: Literal["UPPER", "MIXED"] = "MIXED" if rng.random() < 0.10 else "UPPER"
    include_quote_inch = desc_style in ("concise_commercial", "spec_brand_grade", "dense_commercial_spec") and (rng.random() < 0.13)
    include_single_quoted_brand = (
        (not include_quote_inch)
        and desc_style in ("concise_commercial", "spec_brand_grade", "dense_commercial_spec")
        and (rng.random() < 0.045)
    )
    include_paren_qual = (desc_style != "ultra_short") and (rng.random() < 0.22)
    include_unit_spec = (desc_style != "ultra_short") and (rng.random() < 0.22)
    include_intrinsic_pkg = (desc_style != "ultra_short") and (rng.random() < 0.12)
    primary_pkg_family = str(
        ((goods.get("numberAndTypeOfPackages") or [{}])[0]).get("packageFamily")
        or ctx.get("package_family")
        or "PACKAGE"
    )
    origin_placement = str(ctx.get("origin_placement") or "cargo_line")
    want_goods_origin = bool(ctx.get("want_goods_origin"))
    goods_origin_kind = str(ctx.get("goods_origin_kind") or "standard_country")
    can_origin_in_text = want_goods_origin and (goods_origin_kind == "standard_country")
    embed_origin_in_desc = can_origin_in_text and (origin_placement == "desc_inline")
    if embed_origin_in_desc and desc_style == "ultra_short":
        desc_style = "concise_commercial"

    regime: Literal["standard", "reefer", "dangerous_goods", "breakbulk"] = (
        "dangerous_goods"
        if ctx.get("is_dg")
        else ("reefer" if ctx.get("is_reefer") else ("breakbulk" if ctx.get("is_breakbulk") else "standard"))
    )

    notify_mode = str(ctx.get("notify_mode") or "none")
    notify_list = pts.get("notifyParties") or []
    rep_notify = (
        notify_list[0]
        if (notify_mode == "repeated_consignee" and notify_list and isinstance(notify_list[0], Mapping))
        else None
    )

    _NAMING_ARCHETYPES: tuple[
        Literal[
            "local_founder_surname",
            "regional_geography",
            "short_acronym_initials",
            "industry_compound",
            "traditional_heritage",
            "port_harbor_local",
            "modern_technical",
            "family_brothers_sons",
        ],
        ...,
    ] = (
        "local_founder_surname",
        "regional_geography",
        "short_acronym_initials",
        "industry_compound",
        "traditional_heritage",
        "port_harbor_local",
        "modern_technical",
        "family_brothers_sons",
    )
    _PO_BOX_CCS = frozenset({"AE", "SA", "OM", "QA", "KW", "BH", "JO", "EG", "KE", "ZA", "NG", "AU", "NZ", "US", "CA"})
    _MENA_TRADE_CCS = frozenset({"EG", "AE", "SA", "JO", "KW", "OM", "QA", "BH", "MA", "LB", "IQ", "TN"})
    _NO_SUFFIX_HIGH_CCS = _MENA_TRADE_CCS | frozenset({"TR", "IN", "PK", "BD", "CN", "VN"})
    _LANDMARK_HIGH_CCS = _MENA_TRADE_CCS | frozenset({"IN", "TR", "CN", "PK", "ID", "VN"})

    def _party_req(
        role: Literal[
            "shipper",
            "consignee",
            "notify",
            "notify2",
            "deliveryAgent",
            "forwardingAgent",
            "consolidator",
        ],
        p_obj: Mapping[str, Any],
        extra_contact_obj: Mapping[str, Any] | None = None,
    ) -> PartyLinguisticRequest:
        pm = p_meta_all.get(role) or {}
        cc = str(pm.get("cc") or "GB").upper()
        cname = str(pm.get("country") or TRADING_COUNTRY_NAMES.get(cc, "UNITED KINGDOM"))
        city = str(pm.get("city") or "LONDON")
        target_has_country = bool(p_obj.get("country"))
        cty_in_addr = bool(pm.get("country_printed_in_addr", True)) and target_has_country
        omit_strict = not target_has_country

        cd1 = p_obj.get("contactDetails") or {}
        cd2 = (extra_contact_obj or {}).get("contactDetails") or {}
        need_cn = bool(cd1.get("contactName")) or bool(cd2.get("contactName"))
        email_cnt = max(len(cd1.get("emailAddresses") or []), len(cd2.get("emailAddresses") or []))
        web_cnt = max(len(cd1.get("websiteUrls") or []), len(cd2.get("websiteUrls") or []))

        mixed_name_p = 0.22 if role in ("deliveryAgent", "forwardingAgent") else 0.09
        mixed_addr_p = 0.28 if role == "deliveryAgent" else (0.18 if role == "forwardingAgent" else 0.08)
        casing: Literal["UPPER", "MIXED"] = "MIXED" if rng.random() < mixed_name_p else "UPPER"
        party_naming_arch: Literal[
            "local_founder_surname",
            "regional_geography",
            "short_acronym_initials",
            "industry_compound",
            "traditional_heritage",
            "port_harbor_local",
            "modern_technical",
            "family_brothers_sons",
            "mena_for_trade",
        ] = (
            "mena_for_trade"
            if (cc in _MENA_TRADE_CCS and role in ("shipper", "consignee", "notify", "notify2") and rng.random() < 0.08)
            else rng.choice(_NAMING_ARCHETYPES)
        )
        omit_legal_suffix = (
            (rng.random() < 0.85)
            if party_naming_arch == "mena_for_trade"
            else (rng.random() < (0.44 if cc in _NO_SUFFIX_HIGH_CCS else 0.24))
        )
        name_len_b: Literal["terse_short", "standard", "long_multiline"] = (
            rng.choices(["standard", "long_multiline"], weights=[0.68, 0.32], k=1)[0]
            if party_naming_arch == "mena_for_trade"
            else (
                rng.choices(["terse_short", "standard", "long_multiline"], weights=[0.12, 0.58, 0.30], k=1)[0]
                if role == "deliveryAgent"
                else rng.choices(["terse_short", "standard", "long_multiline"], weights=[0.15, 0.61, 0.24], k=1)[0]
            )
        )
        include_quoted_alias = (
            role in ("shipper", "consignee", "notify")
            and name_len_b != "terse_short"
            and party_naming_arch != "mena_for_trade"
            and rng.random() < 0.035
        )
        addr_casing: Literal["UPPER", "MIXED"] = (
            "MIXED" if (casing == "MIXED" or rng.random() < mixed_addr_p) else "UPPER"
        )
        addr_len_b: Literal[
            "ultra_short_city", "short", "medium", "long_detailed", "very_long_complex"
        ] = (
            rng.choices(
                ["ultra_short_city", "short", "medium", "long_detailed", "very_long_complex"],
                weights=[0.010, 0.140, 0.500, 0.320, 0.030],
                k=1,
            )[0]
            if role == "deliveryAgent"
            else rng.choices(
                ["ultra_short_city", "short", "medium", "long_detailed", "very_long_complex"],
                weights=[0.015, 0.205, 0.528, 0.230, 0.022],
                k=1,
            )[0]
        )
        # Calibrated strictly to REAL-749 / Val-60 / Val-Ext-89 address notation distribution
        # (organic colons ~7%, slashes ~11%, parens ~5%, 1-comma ~25%, 2+ commas ~32%, no-comma ~20%, 0% artificial dash chains!)
        addr_target_words = {
            "ultra_short_city": "3-5 words",
            "short": "4-7 words",
            "medium": "7-11 words",
            "long_detailed": "11-17 words",
            "very_long_complex": "17-25 words",
        }[addr_len_b]
        if addr_len_b == "ultra_short_city":
            addr_notation: Literal[
                "single_comma",
                "standard_comma",
                "no_comma_space",
                "colon_labeled",
                "slash_notation",
                "paren_postal",
            ] = rng.choices(["single_comma", "no_comma_space"], weights=[0.65, 0.35], k=1)[0]
        elif cc in ("TR", "IN", "AE", "CN", "SA", "EG"):
            addr_notation = rng.choices(
                [
                    "single_comma",
                    "standard_comma",
                    "no_comma_space",
                    "colon_labeled",
                    "slash_notation",
                    "paren_postal",
                ],
                weights=[0.23, 0.27, 0.20, 0.12, 0.12, 0.06],
                k=1,
            )[0]
        else:
            addr_notation = rng.choices(
                [
                    "single_comma",
                    "standard_comma",
                    "no_comma_space",
                    "colon_labeled",
                    "slash_notation",
                    "paren_postal",
                ],
                weights=[0.27, 0.34, 0.20, 0.04, 0.09, 0.06],
                k=1,
            )[0]
        contact_name_style: Literal[
            "none", "bare_full_name", "titled_name", "single_or_initial", "dual_contact"
        ] = (
            rng.choices(
                ["bare_full_name", "titled_name", "single_or_initial", "dual_contact"],
                weights=(
                    [0.48, 0.18, 0.10, 0.24]
                    if role == "deliveryAgent"
                    else [0.60, 0.21, 0.11, 0.08]
                ),
                k=1,
            )[0]
            if need_cn
            else "none"
        )
        allow_diac = (cc in _DIACRITIC_COUNTRY_CODES) and (rng.random() < 0.42)
        inc_bldg_p = {
            "ultra_short_city": 0.0,
            "short": 0.0,
            "medium": 0.48,
            "long_detailed": 0.72,
            "very_long_complex": 0.85,
        }[addr_len_b]
        inc_bldg = rng.random() < inc_bldg_p
        inc_pobox = (addr_len_b != "ultra_short_city") and (cc in _PO_BOX_CCS) and (rng.random() < 0.10)
        pobox_hint = rng.randint(1021, 98765) if inc_pobox else None
        landmark_first = (
            addr_len_b in ("short", "medium", "long_detailed")
            and addr_notation != "colon_labeled"
            and not inc_pobox
            and rng.random() < (0.36 if cc in _LANDMARK_HIGH_CCS else 0.18)
        )
        street_hint: int | None = None if (landmark_first or addr_len_b == "ultra_short_city") else rng.randint(1, 989)
        em_style: Literal["corporate", "freemail"] = "freemail" if rng.random() < 0.22 else "corporate"
        return PartyLinguisticRequest(
            role=role,
            countryCode=cc,
            countryName=cname,
            city=city,
            includeCountryInAddress=cty_in_addr,
            omitCountryStrictly=omit_strict,
            casingStyle=casing,
            namingArchetype=party_naming_arch,
            omitLegalSuffix=omit_legal_suffix,
            includeQuotedTradeAlias=include_quoted_alias,
            nameLengthBucket=name_len_b,
            addressCasingStyle=addr_casing,
            addressLengthBucket=addr_len_b,
            addressTargetWords=addr_target_words,
            addressNotationStyle=addr_notation,
            landmarkFirstUnnumbered=landmark_first,
            allowNativeDiacritics=allow_diac,
            includeBuildingOrFloor=inc_bldg,
            includePoBox=inc_pobox,
            poBoxNumberHint=pobox_hint,
            streetNumberHint=street_hint,
            needContactName=need_cn,
            contactNameStyle=contact_name_style,
            emailCount=email_cnt,
            emailStyle=em_style,
            websiteCount=web_cnt,
        )

    party_reqs: list[PartyLinguisticRequest] = []
    if isinstance(pts.get("shipper"), Mapping):
        party_reqs.append(_party_req("shipper", pts["shipper"]))
    if isinstance(pts.get("consignee"), Mapping):
        party_reqs.append(_party_req("consignee", pts["consignee"], extra_contact_obj=rep_notify))
    if notify_mode == "distinct" and notify_list and isinstance(notify_list[0], Mapping) and not notify_list[0].get("sameAs"):
        party_reqs.append(_party_req("notify", notify_list[0]))
    if len(notify_list) >= 2 and isinstance(notify_list[1], Mapping) and not notify_list[1].get("sameAs"):
        party_reqs.append(_party_req("notify2", notify_list[1]))
    for extra_role in ("deliveryAgent", "forwardingAgent", "consolidator"):
        p_val = pts.get(extra_role)
        if isinstance(p_val, Mapping):
            party_reqs.append(_party_req(extra_role, p_val))  # type: ignore[arg-type]

    marks_mode_raw = str(ctx.get("marks_mode") or "none")
    marks_mode: Literal["none", "verbatim_nm", "substantive"] = (
        marks_mode_raw if marks_mode_raw in ("none", "verbatim_nm", "substantive") else "none"  # type: ignore[assignment]
    )
    allow_origin_mark = can_origin_in_text and (marks_mode == "substantive") and (origin_placement == "marks")
    hs_chapters = {str(h)[:2] for h in (ctx.get("hs_codes") or []) if str(h)}
    is_veh_mach_hs = bool(hs_chapters & {"84", "87"})
    marks_archetype: Literal[
        "none",
        "single_brand_or_ref",
        "brand_dest_range",
        "industrial_po_lot",
        "batch_prod_exp_dates",
        "chassis_serial",
        "multi_line_export",
        "order_supplier_ref",
        "long_export_stencil",
        "multi_lot_pairs",
        "as_per_ref",
        "label_like_stencil",
    ] = "none"
    marks_cnt = 0
    marks_use_comma = False
    if marks_mode == "substantive":
        if allow_origin_mark:
            # Ensure >=2-line mark archetypes whenever goods.origin is grounded in marks!
            marks_archetype = rng.choices(
                [
                    "brand_dest_range",
                    "industrial_po_lot",
                    "batch_prod_exp_dates",
                    "multi_line_export",
                    "order_supplier_ref",
                    "long_export_stencil",
                    "multi_lot_pairs",
                    "label_like_stencil",
                ],
                weights=[0.30, 0.12, 0.08, 0.15, 0.10, 0.14, 0.06, 0.05],
                k=1,
            )[0]
        else:
            is_bb_ro = bool(ctx.get("is_breakbulk")) and (
                is_veh_mach_hs or str(ctx.get("package_family") or "") in ("VEHICLE", "UNPACKAGED")
            )
            marks_archetype = rng.choices(
                [
                    "single_brand_or_ref",
                    "brand_dest_range",
                    "industrial_po_lot",
                    "batch_prod_exp_dates",
                    "chassis_serial",
                    "multi_line_export",
                    "order_supplier_ref",
                    "long_export_stencil",
                    "multi_lot_pairs",
                    "as_per_ref",
                    "label_like_stencil",
                ],
                weights=[
                    0.30,
                    0.18,
                    0.06,
                    0.03,
                    0.26 if is_bb_ro else (0.06 if is_veh_mach_hs else 0.0),
                    0.06,
                    0.05,
                    0.09,
                    0.04,
                    0.08,
                    0.06,
                ],
                k=1,
            )[0]
        marks_cnt = {
            "single_brand_or_ref": 1,
            "chassis_serial": 1,
            "as_per_ref": 1,
            "label_like_stencil": rng.choice([2, 3]),
            "brand_dest_range": rng.choice([2, 3]),
            "industrial_po_lot": rng.choice([2, 3]),
            "batch_prod_exp_dates": 3,
            "multi_line_export": rng.choice([3, 4]),
            "order_supplier_ref": rng.choice([2, 3, 4]),
            "long_export_stencil": rng.choice([5, 6, 7]),
            "multi_lot_pairs": rng.choice([6, 7, 8]),
        }[marks_archetype]
        marks_use_comma = rng.random() < 0.14

    handling_cnt = max(0, min(2, int(ctx.get("handling_count") or 0)))
    handling_archetypes: list[str] = []
    if handling_cnt > 0:
        if regime == "reefer":
            h_pool = ["reefer_humidity", "reefer_vent_open", "reefer_vent_closed", "cold_clean_storage"]
            h_w = [0.30, 0.25, 0.25, 0.20]
        elif regime == "dangerous_goods":
            h_pool = ["stowage_imdg", "on_deck_risk", "under_deck_or_hold", "stackability"]
            h_w = [0.46, 0.24, 0.15, 0.15]
        else:
            h_pool = [
                "stackability",
                "on_deck_risk",
                "moisture_dry",
                "cold_clean_storage",
                "under_deck_or_hold",
                "care_orientation",
            ]
            h_w = [0.28, 0.20, 0.16, 0.12, 0.12, 0.12]
        first_h = rng.choices(h_pool, weights=h_w, k=1)[0]
        handling_archetypes.append(first_h)
        if handling_cnt == 2:
            compat_h = [
                x
                for x in h_pool
                if x != first_h
                and not (first_h.startswith("reefer_vent") and x.startswith("reefer_vent"))
            ]
            handling_archetypes.append(rng.choice(compat_h or h_pool))
    handling_casing: Literal["UPPER", "MIXED"] = "MIXED" if rng.random() < 0.30 else "UPPER"
    gen_carrier = (
        not bool(ctx.get("carrier_unbranded"))
        and not bool(ctx.get("preserve_carrier_name"))
        and bool((tgt.get("transport") or {}).get("carrierName"))
    )
    carrier_casing: Literal["UPPER", "MIXED"] = "MIXED" if rng.random() < 0.38 else "UPPER"
    carrier_word_bucket: Literal[
        "one_word_brand", "two_word_brand", "three_word", "four_plus_legal"
    ] = rng.choices(
        ["one_word_brand", "two_word_brand", "three_word", "four_plus_legal"],
        weights=[0.05, 0.20, 0.28, 0.47],
        k=1,
    )[0]
    carrier_start_letter = rng.choice("ABCDEFGHJKLMNOPRSTUVWZ")
    carrier_naming_style: Literal[
        "port_or_sea_geo",
        "founder_surname",
        "acronym_plus_line",
        "mythic_or_compass",
        "regional_merchant",
        "modern_compound",
    ] = rng.choice(
        [
            "port_or_sea_geo",
            "founder_surname",
            "acronym_plus_line",
            "mythic_or_compass",
            "regional_merchant",
            "modern_compound",
        ]
    )
    dg_meta = dict(ctx["dg_meta"]) if isinstance(ctx.get("dg_meta"), Mapping) else None
    ukgt_concept = (
        str(dg_meta["properShippingName"])
        if (regime == "dangerous_goods" and dg_meta and dg_meta.get("properShippingName"))
        else str(ctx.get("ukgt_phrase") or goods.get("description") or "")
    )

    return R35LinguisticRequest(
        docSeed=doc_seed,
        corridor=str(ctx.get("corridor") or "other"),
        shippedOnBoardDate=(
            str(tgt.get("shippedOnBoardDate") or tgt.get("issueDate") or "").strip() or None
        ),
        originCountry=str(ctx.get("orig_country") or ""),
        originPort=str(ctx.get("pol_name") or ""),
        destinationCountry=str(ctx.get("dest_country") or ""),
        destinationPort=str(ctx.get("pod_name") or ""),
        hsCodes=[str(h) for h in (ctx.get("hs_codes") or [])],
        ukgtConcept=ukgt_concept,
        packageSummary=_format_pkg_context(goods),
        primaryPackageFamily=primary_pkg_family,
        regime=regime,
        reeferTempCelsius=float(ctx["temp_celsius"]) if ctx.get("temp_celsius") is not None else None,
        dangerousGoods=dg_meta,
        descriptionStyle=desc_style,
        descriptionTargetWords=desc_target_words,
        descriptionFormatArchetype=desc_format_arch,
        descriptionLineCount=desc_line_count,
        descriptionPunctStyle=desc_punct_style,
        descriptionCasing=desc_casing,
        includeQuoteOrInchSpec=include_quote_inch,
        includeSingleQuotedBrand=include_single_quoted_brand,
        includeParentheticalQualifier=include_paren_qual,
        includeUnitSpec=include_unit_spec,
        includeIntrinsicPkg=include_intrinsic_pkg,
        embedOriginInDesc=embed_origin_in_desc,
        parties=party_reqs,
        marksMode=marks_mode,
        marksArchetype=marks_archetype,
        marksLineCount=marks_cnt,
        marksUseComma=marks_use_comma,
        allowOriginMark=allow_origin_mark,
        handlingCount=handling_cnt,
        handlingArchetypes=handling_archetypes,
        handlingCasing=handling_casing,
        generateCarrierName=gen_carrier,
        carrierWordBucket=carrier_word_bucket,
        carrierStartLetter=carrier_start_letter,
        carrierNamingStyle=carrier_naming_style,
        carrierTier=str(ctx.get("carrier_tier") or "major_liner"),
        carrierHqCity=str(ctx.get("carrier_hq_city") or "ROTTERDAM"),
        carrierHqCountry=str(ctx.get("carrier_hq_country") or "NETHERLANDS"),
        carrierCasing=carrier_casing,
        carrierSubsidiaryDeliveryAgent=bool(
            gen_carrier and ctx.get("delivery_agent_is_carrier_subsidiary") and isinstance(pts.get("deliveryAgent"), Mapping)
        ),
    )


def _has_forbidden_brand(text: str) -> str | None:
    if not text:
        return None
    for pat in _FORBIDDEN_BRAND_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(0)
    detected = _detect_brands(text)
    if detected:
        return sorted(detected)[0]
    return None


def _address_mentions_country(addr: str, cc: str, country_name: str) -> bool:
    addr_u = addr.upper()
    aliases = (country_name.upper(), *_COUNTRY_ALIASES.get(cc.upper(), ()))
    for alias in aliases:
        if not alias:
            continue
        if re.search(rf"(?<![A-Z0-9]){re.escape(alias)}(?![A-Z0-9])", addr_u):
            return True
    return False


_HANDLING_ARCHETYPE_PATTERNS: dict[str, re.Pattern[str]] = {
    "stackability": re.compile(r"\b(?:UNSTACKABLE|NON[\s-]?STACKABLE|DO\s+NOT\s+(?:DOUBLE\s+)?STACK|STACK)\b", re.I),
    "on_deck_risk": re.compile(r"\b(?:ON\s+DECK|SHIPPER'?S?\s+(?:SOLE\s+)?RISK)\b", re.I),
    "reefer_vent_open": re.compile(r"\b(?:VENT(?:ILATION|\.)?|CBM/?H(?:R)?|CMH|OPEN|AIR\s+EXCHANGE)\b", re.I),
    "reefer_vent_closed": re.compile(r"\bCLOSED\b", re.I),
    "reefer_humidity": re.compile(r"\b(?:HUMIDITY|DEHUMIDIFICATION|DEHUMIDIFY|RH)\b", re.I),
    "cold_clean_storage": re.compile(r"\b(?:COLD|COOL|CLEAN|TREATMENT|PROTOCOL)\b", re.I),
    "moisture_dry": re.compile(r"\b(?:DRY|MOISTURE|HUMID|WATERPROOF)\b", re.I),
    "under_deck_or_hold": re.compile(r"\b(?:UNDER\s+DECK|HOLD|HOLDS|BELOW\s+DECK|STOWAGE)\b", re.I),
    "stowage_imdg": re.compile(r"\b(?:STOWAGE|CATEGORY|SEGREGATION|EMS\b|HEAT\s+SOURCES?|LIVING\s+QUARTERS|IMDG)\b", re.I),
    "care_orientation": re.compile(r"\b(?:FRAGILE|CARE|THIS\s+SIDE\s+UP|HOOKS?|UPRIGHT)\b", re.I),
}


def _stable_role_seed(doc_seed: int, role: str, salt: int) -> int:
    """Process-independent deterministic RNG seed combining `doc_seed`, `role`, and `salt`."""
    return doc_seed ^ (zlib.crc32(role.encode("ascii")) & 0xFFFFFFFF) ^ salt


def _apply_verbatim_address_quirk(addr: str, rng: random.Random) -> str:
    """Inject realistic Real-600 verbatim B/L punctuation quirks (~44% of addresses, incl. ~2.5% raw `\\`)
    so extractors copy messy real OCR punctuation faithfully instead of 'tidying up' tight commas/hyphens/dots
    and properly JSON-escape literal OCR backslashes (`\\\\`).

    Applied identically to target JSON BEFORE HTML rendering so target and OCR match verbatim.
    Each quirk occupies a disjoint probability slice so rates remain tightly calibrated.
    """
    roll = rng.random()
    if roll < 0.025:
        # Authentic raw OCR backslash (`ROOM 402\\B`, `NO. 45\\2`, `PLOT 14\\IKITELLI`) matching REAL-149 2.7%!
        # Strictly replaces an existing separator (preserving 100% of alphanumeric tokens!).
        if "/" in addr:
            return addr.replace("/", "\\", 1)
        if " - " in addr:
            return addr.replace(" - ", "\\", 1)
        if ", " in addr:
            return addr.replace(", ", "\\", 1)
        return addr
    if roll < 0.15:
        if ", " in addr:
            # Tight comma without space (`MAH.,ADNAN`, `DORTMUND,17344`, `ALEXANDRIA,EGYPT`)
            parts = addr.split(", ")
            idx = rng.randrange(len(parts) - 1)
            parts[idx] = parts[idx] + "," + parts[idx + 1]
            del parts[idx + 1]
            return ", ".join(parts)
        return addr
    if roll < 0.25:
        if " - " in addr:
            # Tight hyphen (`-EL MOHANDESSIN -GIZA` or `NAGPUR- 441122`)
            repl = rng.choice([" -", "- ", "-"])
            return addr.replace(" - ", repl)
        if ", " in addr:
            # Convert one `, ` to tight `-X` (`DAMIETTA -ALSAAY`)
            parts = addr.split(", ")
            idx = rng.randrange(len(parts) - 1)
            parts[idx] = parts[idx] + " -" + parts[idx + 1]
            del parts[idx + 1]
            return ", ".join(parts)
        return addr
    if roll < 0.30:
        if ", " in addr:
            # Space before comma (`CAIRO , EGYPT`)
            parts = addr.split(", ")
            idx = len(parts) - 2
            parts[idx] = parts[idx] + " , " + parts[idx + 1]
            del parts[idx + 1]
            return ", ".join(parts)
        return addr
    if roll < 0.38:
        # Tight `NO:38` / `NO.38` / `P.O.BOX NO.400` / `UNIT NO.201` / `CAD.NO:38`
        s2 = re.sub(r"\b(CAD\.|ST\.|RD\.)\s+(NO\.?:?)", r"\1\2", addr, count=1, flags=re.I)
        s2 = re.sub(r"\bP\.?\s*O\.?\s+BOX\s+(NO\.?:?)\s+", r"P.O.BOX \1", s2, count=1, flags=re.I)
        s2 = re.sub(r"\b(NO[.:])\s+", r"\1", s2, count=1, flags=re.I)
        return s2
    if roll < 0.43:
        # Parenthesized trailing 5-6 digit postcode (`CHINA (215026)`) matching real CN/IN/EG B/Ls
        m_pc = re.search(r"(?:,\s*|\s+)(\d{5,6})\s*$", addr)
        if m_pc:
            return addr[: m_pc.start()] + f" ({m_pc.group(1)})"
    if roll < 0.48 and not addr.endswith("."):
        # Trailing period (`NAGPUR- 441122 INDIA.`)
        return addr + "."
    return addr


def _apply_verbatim_desc_quirk(desc: str, rng: random.Random) -> str:
    """Occasional verbatim tight-hyphen, tight-comma, or tight-colon quirk (~16%) matching Real-600 cargo text."""
    if rng.random() >= 0.16:
        return desc
    if " - " in desc:
        return desc.replace(" - ", rng.choice([" -", "- "]), 1)
    if ", " in desc and rng.random() < 0.50:
        return desc.replace(", ", ",", 1)
    if ": " in desc:
        return desc.replace(": ", ":", 1)
    return desc


def _sanitize_output_ascii(
    out: R35LinguisticOutput,
    req: R35LinguisticRequest | None = None,
) -> R35LinguisticOutput:
    """Lossless Latin-to-ASCII transliteration + deterministic casing enforcement matching Real-600."""
    req_by_role = {p.role: p for p in req.parties} if req is not None else {}
    clean_parties: list[GeneratedPartyText] = []
    for p in out.parties:
        p_req = req_by_role.get(p.role)
        use_diac = bool(p_req is not None and p_req.allowNativeDiacritics)
        nm = to_ocr_safe_latin(p.name) if use_diac else to_ocr_safe_ascii(p.name)
        ad = to_ocr_safe_latin(p.addressLine) if use_diac else to_ocr_safe_ascii(p.addressLine)
        cn = to_ocr_safe_ascii(p.contactName) if p.contactName is not None else None
        if p_req is not None:
            if p_req.casingStyle == "UPPER":
                nm = nm.upper()
            if p_req.addressCasingStyle == "UPPER":
                ad = ad.upper()
            if p_req.addressNotationStyle == "no_comma_space":
                ad = " ".join(re.sub(r",(?!\d)", " ", ad).split())
            if cn is not None:
                if p_req.contactNameStyle == "bare_full_name":
                    cn = re.sub(r"^(?:MR|MS|MRS|DR|ENG)\.?\s+", "", cn, flags=re.I).strip() or cn
                if p_req.casingStyle == "UPPER":
                    cn = cn.upper()
        ems = [to_ocr_safe_ascii(e) for e in p.emailAddresses]
        wbs = [to_ocr_safe_ascii(w) for w in p.websiteUrls]
        if p_req is not None and p_req.casingStyle == "UPPER":
            # Match Real-600 (~59% ALL-CAPS emails/websites when party block is UPPER!)
            e_rng = random.Random(_stable_role_seed(req.docSeed if req else 0, p.role, 0x454D414C))
            if e_rng.random() < 0.62:
                ems = [e.upper() for e in ems]
                wbs = [w.upper() for w in wbs]
        clean_parties.append(
            GeneratedPartyText(
                role=p.role,
                name=nm,
                addressLine=ad,
                contactName=cn,
                emailAddresses=ems,
                websiteUrls=wbs,
            )
        )
    gd_lines = [to_ocr_safe_ascii(line) for line in out.goodsDescriptionLines if to_ocr_safe_ascii(line)]
    if req is not None and req.descriptionCasing == "UPPER":
        gd_lines = [line.upper() for line in gd_lines]
    if req is not None and not req.includeQuoteOrInchSpec:
        gd_lines = [line.replace('"', "") for line in gd_lines]
    car = to_ocr_safe_ascii(out.carrierName) if out.carrierName is not None else None
    if car is not None and req is not None and req.carrierCasing == "UPPER":
        car = car.upper()
    mks = (
        [to_ocr_safe_ascii(m) for m in out.marksAndNumbers]
        if out.marksAndNumbers is not None
        else None
    )
    if mks is not None and req is not None:
        m_rng = random.Random(req.docSeed ^ 0x4D4B43)
        if m_rng.random() < 0.88:
            mks = [m.upper() for m in mks]
    his = (
        [to_ocr_safe_ascii(h) for h in out.handlingInstructions]
        if out.handlingInstructions is not None
        else None
    )
    if his is not None and req is not None and req.handlingCasing == "UPPER":
        # Preserve canonical `EmS` capitalization while uppercasing standard directives
        his = [h if "EmS" in h else h.upper() for h in his]
    return R35LinguisticOutput(
        goodsDescriptionLines=gd_lines,
        carrierName=car,
        parties=clean_parties,
        marksAndNumbers=mks,
        handlingInstructions=his,
    )


def validate_r35_linguistic_output(
    req: R35LinguisticRequest,
    raw_out: R35LinguisticOutput,
) -> tuple[R35LinguisticOutput, list[str]]:
    """Sanitize to ASCII and deterministically validate every R35 v30 linguistic & purity invariant."""
    out = _sanitize_output_ascii(raw_out, req=req)
    errors: list[str] = []
    allow_egypt = (
        req.corridor == "egypt_acid"
        or req.originCountry.upper() == "EGYPT"
        or req.destinationCountry.upper() == "EGYPT"
        or any(p.countryCode.upper() == "EG" for p in req.parties)
    )

    # 1. Goods Description Lines checks
    gd_lines = out.goodsDescriptionLines
    gd = out.goodsDescription
    if not (1 <= len(gd_lines) <= 5):
        errors.append(
            f"goodsDescriptionLines must have 1-5 non-empty lines (requested {req.descriptionLineCount}); got {len(gd_lines)}"
        )
    elif req.descriptionStyle in ("ultra_short", "concise_commercial") and len(gd_lines) != 1:
        errors.append(
            f"goodsDescriptionLines must have exactly 1 line for style={req.descriptionStyle}; got {len(gd_lines)}"
        )
    elif req.descriptionStyle == "multi_item_stacked" and len(gd_lines) < 2:
        errors.append(
            f"goodsDescriptionLines must have >=2 stacked item lines for style='multi_item_stacked'; got {gd_lines!r}"
        )
    elif req.descriptionStyle == "dense_commercial_spec" and len(gd_lines) < 2:
        errors.append(
            f"goodsDescriptionLines must have >=2 lines for style='dense_commercial_spec'; got {gd_lines!r}"
        )
    if any(";" in ln for ln in gd_lines):
        errors.append(
            f"goodsDescriptionLines must NOT contain semicolons ';' (use separate array elements instead): {gd_lines!r}"
        )
    min_len, max_len = {
        "ultra_short": (4, 38),
        "concise_commercial": (12, 92),
        "spec_brand_grade": (38, 185),
        "multi_item_stacked": (45, 280),
        "dense_commercial_spec": (125, 480),
    }[req.descriptionStyle]
    if not (min_len <= len(gd) <= max_len):
        errors.append(
            f"goodsDescription total length {len(gd)} outside [{min_len}, {max_len}] for style={req.descriptionStyle}"
        )
    if req.includeParentheticalQualifier and not re.search(r"\([A-Za-z0-9][A-Za-z0-9 .,&/-]{0,36}\)", gd):
        errors.append(
            f"goodsDescription must include a realistic parenthetical qualifier '(...)' when includeParentheticalQualifier=true: {gd!r}"
        )
    if req.includeSingleQuotedBrand and "'" not in gd:
        errors.append(
            f"goodsDescription must include a single-quoted brand/grade tail (e.g. 'KRONOS' BRAND) when includeSingleQuotedBrand=true: {gd!r}"
        )
    if _CARGO_BOILERPLATE.fullmatch(gd.strip(" .,;:")):
        errors.append(f"goodsDescription is standalone carrier boilerplate: {gd!r}")
    if req.regime != "reefer" and _DRY_FROZEN_CONFLICT_RE.search(gd):
        psn_u = str((req.dangerousGoods or {}).get("properShippingName") or "").upper()
        if not (req.regime == "dangerous_goods" and _DRY_FROZEN_CONFLICT_RE.search(psn_u)):
            errors.append(
                f"goodsDescription mentions frozen/chilled/refrigerated cargo under non-reefer regime={req.regime!r}: {gd!r}"
            )
    # Zero contradictory specific package nouns (kills 18.95% v30 LLM contradiction defect!)
    pkg_sum_u = req.packageSummary.upper()
    prim_fam_u = req.primaryPackageFamily.upper()
    concept_u = req.ukgtConcept.upper()
    for fam_k, noun_pat in _SPECIFIC_PKG_NOUN_FAMILIES:
        if noun_pat.search(gd):
            if fam_k == prim_fam_u or fam_k in pkg_sum_u or noun_pat.search(pkg_sum_u):
                continue
            # Allow generic PACKAGE / PIECE / UNIT / OTHER_PACKAGE_TYPE to describe inner retail packing
            if prim_fam_u in ("PACKAGE", "PIECE", "UNIT", "OTHER_PACKAGE_TYPE"):
                continue
            # Allow commodity-intrinsic nouns explicitly named in the HS concept (e.g. 'GLASS BOTTLES' on PALLET)
            if noun_pat.search(concept_u):
                continue
            errors.append(
                f"goodsDescription mentions conflicting package noun ({fam_k}) incompatible with primaryPackageFamily={prim_fam_u} ({req.packageSummary!r}): {gd!r}"
            )
            break
    for mat_k, mat_pat in _UNAUTHORIZED_PKG_MATERIAL_PATTERNS:
        m_mat = mat_pat.search(gd)
        if m_mat:
            mat_word = m_mat.group(0).split()[0].upper()
            if mat_word not in pkg_sum_u and mat_word not in concept_u:
                errors.append(
                    f"goodsDescription invents unauthorized packaging material ({mat_k}: {m_mat.group(0)!r}) absent from packageSummary={req.packageSummary!r}: {gd!r}"
                )
                break
    if _PLACEHOLDER_RE.search(gd):
        errors.append(f"goodsDescription contains placeholder text: {gd!r}")
    if _DOUBLED_WORD_RE.search(gd):
        errors.append(f"goodsDescription has doubled consecutive word: {gd!r}")
    gd_brand = _has_forbidden_brand(gd)
    if gd_brand:
        errors.append(f"goodsDescription leaks forbidden real carrier/forwarder brand: {gd_brand!r}")
    if _has_shipment_weight_or_volume_leak(gd):
        errors.append(f"goodsDescription violates weight_or_volume_in_desc: {gd!r}")
    for err_k, pat in _V30_GOODS_LEAK_PATTERNS:
        if pat.search(gd):
            errors.append(f"goodsDescription violates {err_k}: {gd!r}")
    if req.embedOriginInDesc:
        orig_cc_k = next(
            (k for k, v in TRADING_COUNTRY_NAMES.items() if v.upper() == req.originCountry.upper()),
            "",
        )
        if not _address_mentions_country(gd, orig_cc_k, req.originCountry):
            errors.append(
                f"goodsDescriptionLines must include origin country {req.originCountry!r} when embedOriginInDesc=true: {gd!r}"
            )
        elif not _MARK_ORIGIN_RE.search(gd):
            errors.append(
                f"goodsDescriptionLines must include explicit 'MADE IN' or 'ORIGIN:' cue when embedOriginInDesc=true: {gd!r}"
            )
    elif _MARK_ORIGIN_RE.search(gd):
        errors.append(
            f"goodsDescriptionLines contains MADE IN/ORIGIN while embedOriginInDesc=false: {gd!r}"
        )
    if not allow_egypt and (
        _EGYPT_CORRIDOR_RE.search(gd) or re.search(r"\b(?:EGYPT|CAIRO|ALEXANDRIA)\b", gd, re.I)
    ):
        errors.append(f"goodsDescription leaks Egypt/ACID on non-Egypt doc: {gd!r}")
    if req.regime == "dangerous_goods" and req.dangerousGoods:
        psn = str(req.dangerousGoods.get("properShippingName") or "").upper()
        psn_toks = [t for t in re.findall(r"[A-Z0-9]{4,}", psn) if t not in ("WITH", "FROM", "SOLID", "LIQUID")]
        gd_u = gd.upper()
        if psn and psn not in gd_u and psn_toks:
            matched = sum(1 for t in psn_toks if t in gd_u)
            if matched / len(psn_toks) < 0.70:
                errors.append(
                    f"DG goodsDescription must incorporate properShippingName {psn!r}; got {gd!r}"
                )

    # 2. Carrier Name checks (v30 BUGFIX: allow authentic 1-2 word brands matching REAL-149's 22.2%!)
    if req.generateCarrierName:
        cn = out.carrierName or ""
        cn_words = cn.split()
        if req.carrierWordBucket == "one_word_brand":
            if len(cn_words) != 1 or not (4 <= len(cn) <= 24):
                errors.append(f"carrierName must be 1 word (4-24 chars) for one_word_brand; got {cn!r}")
        elif req.carrierWordBucket == "two_word_brand":
            if not (1 <= len(cn_words) <= 2) or not (5 <= len(cn) <= 34):
                errors.append(f"carrierName must be 1-2 words (5-34 chars) for two_word_brand; got {cn!r}")
        elif req.carrierWordBucket == "three_word":
            if not (2 <= len(cn_words) <= 4) or not (8 <= len(cn) <= 48):
                errors.append(f"carrierName must be 2-4 words (8-48 chars) for three_word; got {cn!r}")
            elif not _CARRIER_AUTH_TOKEN_RE.search(cn):
                errors.append(f"carrierName missing realistic legal/maritime token: {cn!r}")
        else:
            if not (3 <= len(cn_words) <= 8) or not (12 <= len(cn) <= 64):
                errors.append(f"carrierName must be 3+ words (12-64 chars) for four_plus_legal; got {cn!r}")
            elif not _CARRIER_AUTH_TOKEN_RE.search(cn):
                errors.append(f"carrierName missing realistic legal/maritime token: {cn!r}")
        if _PLACEHOLDER_RE.search(cn) or _DOUBLED_WORD_RE.search(cn):
            errors.append(f"carrierName has placeholder or doubled word: {cn!r}")
        cn_brand = _has_forbidden_brand(cn)
        if cn_brand:
            errors.append(f"carrierName leaks forbidden real carrier brand: {cn_brand!r}")
        if not allow_egypt and (
            _EGYPT_CORRIDOR_RE.search(cn) or re.search(r"\b(?:EGYPT|CAIRO|ALEXANDRIA)\b", cn, re.I)
        ):
            errors.append(f"carrierName leaks Egypt on non-Egypt doc: {cn!r}")
    elif out.carrierName is not None:
        errors.append("carrierName must be null when generateCarrierName=false")

    # 3. Party checks
    req_by_role = {p.role: p for p in req.parties}
    out_by_role = {p.role: p for p in out.parties}
    if len(out.parties) != len(req.parties) or set(out_by_role.keys()) != set(req_by_role.keys()):
        errors.append(
            f"parties roles mismatch: expected {sorted(req_by_role.keys())}, got {sorted(out_by_role.keys())}"
        )

    seen_names: set[str] = set()
    if out.carrierName:
        seen_names.add(re.sub(r"[^a-z0-9]", "", out.carrierName.lower()))

    for role, p_req in req_by_role.items():
        p_out = out_by_role.get(role)
        if p_out is None:
            continue
        nm = p_out.name
        ad = p_out.addressLine
        if not (4 <= len(nm) <= 105):
            errors.append(f"parties.{role}.name length {len(nm)} outside [4, 105]: {nm!r}")
        elif p_req.nameLengthBucket == "terse_short" and len(nm) > 26:
            errors.append(
                f"parties.{role}.name length {len(nm)} too long for nameLengthBucket='terse_short' (need <=26): {nm!r}"
            )
        elif p_req.nameLengthBucket == "long_multiline" and len(nm) < 38:
            errors.append(
                f"parties.{role}.name length {len(nm)} too short for nameLengthBucket='long_multiline' (need >=38): {nm!r}"
            )
        if re.search(r"\b(?:SAME\s+AS|TO\s+THE?\s*ORDER)\b", nm, re.I):
            errors.append(f"parties.{role}.name contains forbidden directive: {nm!r}")
        if p_req.namingArchetype == "mena_for_trade" and not re.search(r"\bFOR\s+[A-Z&/\-\s]{3,}", nm, re.I):
            errors.append(
                f"parties.{role}.name must include authentic 'FOR IMPORT/TRADING/...' phrase for namingArchetype='mena_for_trade': {nm!r}"
            )
        if p_req.includeQuotedTradeAlias and '"' not in nm:
            errors.append(
                f"parties.{role}.name must include a quoted trade alias for includeQuotedTradeAlias=true: {nm!r}"
            )
        if p_req.landmarkFirstUnnumbered and re.match(r"^(?:NO\.?\s*)?\d+\b", ad, re.I):
            errors.append(
                f"parties.{role}.addressLine must start with a named landmark/zone/village (no leading street number) for landmarkFirstUnnumbered=true: {ad!r}"
            )
        if _PLACEHOLDER_RE.search(nm) or _DOUBLED_WORD_RE.search(nm):
            errors.append(f"parties.{role}.name has placeholder or doubled word: {nm!r}")
        if _ADDRESS_CONTAMINATION.search(ad):
            errors.append(f"parties.{role}.addressLine contains tax/contact prefix forbidden by R35 schema: {ad!r}")
        nm_brand = _has_forbidden_brand(nm)
        if nm_brand:
            errors.append(f"parties.{role}.name leaks real carrier/forwarder brand {nm_brand!r}: {nm!r}")
        nm_norm = re.sub(r"[^a-z0-9]", "", nm.lower())
        if nm_norm in seen_names:
            errors.append(f"parties.{role}.name duplicates another distinct entity in same doc: {nm!r}")
        seen_names.add(nm_norm)

        if p_req.addressLengthBucket == "ultra_short_city":
            if not (6 <= len(ad) <= 36):
                errors.append(
                    f"parties.{role}.addressLine length {len(ad)} outside [6, 36] for ultra_short_city: {ad!r}"
                )
        elif p_req.addressLengthBucket == "very_long_complex":
            if not (108 <= len(ad) <= 195):
                errors.append(
                    f"parties.{role}.addressLine length {len(ad)} outside [108, 195] for very_long_complex: {ad!r}"
                )
        else:
            if not (16 <= len(ad) <= 135):
                errors.append(f"parties.{role}.addressLine length {len(ad)} outside [16, 135]: {ad!r}")
            elif p_req.addressLengthBucket == "long_detailed" and len(ad) < 68:
                extra_hint = (
                    " — expand building/street/zone/postal and do NOT add country name!"
                    if p_req.omitCountryStrictly
                    else ""
                )
                errors.append(
                    f"parties.{role}.addressLine length {len(ad)} too short for addressLengthBucket='long_detailed' (need >=68{extra_hint}): {ad!r}"
                )
            elif p_req.addressLengthBucket == "short" and len(ad) > 62:
                errors.append(
                    f"parties.{role}.addressLine length {len(ad)} too long for addressLengthBucket='short' (need <=62): {ad!r}"
                )
        if p_req.addressNotationStyle == "colon_labeled" and ":" not in ad:
            errors.append(
                f"parties.{role}.addressLine must include authentic colon notation (e.g. NO:15, BLDG:4, STATE:) for addressNotationStyle='colon_labeled': {ad!r}"
            )
        elif p_req.addressNotationStyle == "slash_notation" and "/" not in ad:
            errors.append(
                f"parties.{role}.addressLine must include authentic slash notation (e.g. 2/F, ROOM 402/B, CITY/COUNTRY) for addressNotationStyle='slash_notation': {ad!r}"
            )
        elif p_req.addressNotationStyle == "paren_postal" and ("(" not in ad or ")" not in ad):
            errors.append(
                f"parties.{role}.addressLine must include parenthesized postal/zone (e.g. (215026)) for addressNotationStyle='paren_postal': {ad!r}"
            )
        elif (
            p_req.addressNotationStyle == "single_comma"
            and p_req.addressLengthBucket != "very_long_complex"
            and ad.count(",") > 1
        ):
            errors.append(
                f"parties.{role}.addressLine has {ad.count(',')} commas for addressNotationStyle='single_comma' (need <=1): {ad!r}"
            )
        if _ADDR_FORBIDDEN_RE.search(ad):
            errors.append(f"parties.{role}.addressLine contains forbidden prefix/contact/tax token: {ad!r}")
        if _PLACEHOLDER_RE.search(ad) or _DOUBLED_WORD_RE.search(ad):
            errors.append(f"parties.{role}.addressLine has placeholder or doubled word: {ad!r}")
        if nm_norm and len(nm_norm) >= 8 and nm_norm in re.sub(r"[^a-z0-9]", "", ad.lower()):
            errors.append(f"parties.{role}.addressLine repeats company name {nm!r}")
        if p_req.includeCountryInAddress and not _address_mentions_country(ad, p_req.countryCode, p_req.countryName):
            errors.append(
                f"parties.{role}.addressLine must include {p_req.countryName} (or alias) when includeCountryInAddress=true: {ad!r}"
            )
        if p_req.omitCountryStrictly:
            if _address_mentions_country(ad, p_req.countryCode, p_req.countryName):
                long_hint = (
                    " (remove country name and add building/street/postal detail to keep length >= 68)"
                    if p_req.addressLengthBucket == "long_detailed"
                    else ""
                )
                errors.append(
                    f"parties.{role}.addressLine must NOT mention {p_req.countryName} when omitCountryStrictly=true{long_hint}: {ad!r}"
                )
            else:
                ad_u = ad.upper()
                for c_tok in _ALL_COUNTRY_NAMES_UPPER:
                    if re.search(rf"(?<![A-Z]){re.escape(c_tok)}(?![A-Z])", ad_u):
                        errors.append(
                            f"parties.{role}.addressLine mentions country {c_tok!r} while omitCountryStrictly=true: {ad!r}"
                        )
                        break
        if not allow_egypt and p_req.countryCode != "EG":
            if _EGYPT_CORRIDOR_RE.search(ad) or re.search(r"\b(?:EGYPT|CAIRO|ALEXANDRIA)\b", ad, re.I):
                errors.append(f"parties.{role}.addressLine leaks Egypt on non-Egypt party: {ad!r}")
            if _EGYPT_CORRIDOR_RE.search(nm) or re.search(r"\b(?:EGYPT|CAIRO|ALEXANDRIA)\b", nm, re.I):
                errors.append(f"parties.{role}.name leaks Egypt on non-Egypt party: {nm!r}")

        # Contacts exactness
        if p_req.needContactName:
            max_cn_len = 68 if p_req.contactNameStyle == "dual_contact" else 48
            if not p_out.contactName or not (3 <= len(p_out.contactName) <= max_cn_len):
                errors.append(f"parties.{role}.contactName required (3-{max_cn_len} chars), got {p_out.contactName!r}")
            elif _PLACEHOLDER_RE.search(p_out.contactName):
                errors.append(f"parties.{role}.contactName placeholder: {p_out.contactName!r}")
            elif p_req.contactNameStyle == "titled_name" and not re.match(
                r"^(?:MR|MS|MRS|DR|ENG)\.?\s+", p_out.contactName, flags=re.I
            ):
                errors.append(
                    f"parties.{role}.contactName must start with MR./MS./MRS./DR./ENG. for contactNameStyle='titled_name': {p_out.contactName!r}"
                )
            elif p_req.contactNameStyle == "dual_contact":
                dual_parts = [seg.strip() for seg in p_out.contactName.split(";") if seg.strip()]
                if len(dual_parts) != 2 or any(len(seg) < 3 for seg in dual_parts):
                    errors.append(
                        f"parties.{role}.contactName must contain TWO distinct names separated by '; ' for contactNameStyle='dual_contact': {p_out.contactName!r}"
                    )
        elif p_out.contactName is not None:
            errors.append(f"parties.{role}.contactName must be null when needContactName=false")

        if len(p_out.emailAddresses) != p_req.emailCount:
            errors.append(
                f"parties.{role}.emailAddresses count {len(p_out.emailAddresses)} != {p_req.emailCount}"
            )
        for em in p_out.emailAddresses:
            if not _EMAIL_RE.fullmatch(em) or "example." in em.lower() or "test." in em.lower():
                errors.append(f"parties.{role} invalid email: {em!r}")
            if _has_forbidden_brand(em):
                errors.append(f"parties.{role} email leaks real carrier brand: {em!r}")

        if len(p_out.websiteUrls) != p_req.websiteCount:
            errors.append(
                f"parties.{role}.websiteUrls count {len(p_out.websiteUrls)} != {p_req.websiteCount}"
            )
        for wb in p_out.websiteUrls:
            if not _WEBSITE_RE.fullmatch(wb) or "example." in wb.lower() or "test." in wb.lower():
                errors.append(f"parties.{role} invalid website: {wb!r}")
            if _has_forbidden_brand(wb):
                errors.append(f"parties.{role} website leaks real carrier brand: {wb!r}")

    # 4. Shipping Marks checks (v30: 1..8 lines, single_brand_or_ref <=48c, 5-8 line long/multi-lot stencils!)
    if req.marksMode == "substantive":
        mks = out.marksAndNumbers
        if not mks or not (1 <= len(mks) <= 8):
            errors.append(f"marksAndNumbers must have 1-8 lines when marksMode=substantive; got {mks!r}")
        else:
            if req.marksArchetype == "single_brand_or_ref" and (len(mks) != 1 or len(mks[0]) > 50):
                errors.append(
                    f"marksAndNumbers must be 1 line (<=50 chars) for marksArchetype='single_brand_or_ref'; got {mks!r}"
                )
            elif req.marksArchetype == "chassis_serial" and (
                len(mks) != 1 or not re.search(r"\b(?:CHASSIS|SERIAL|VIN|S/?N)\b", mks[0], re.I)
            ):
                errors.append(
                    f"marksAndNumbers must be 1 CHASSIS/SERIAL/VIN line for marksArchetype='chassis_serial'; got {mks!r}"
                )
            elif req.marksArchetype == "batch_prod_exp_dates" and (
                len(mks) < 2 or not any(re.search(r"\b(?:BATCH|PROD|EXP|MFG)\b", m, re.I) for m in mks)
            ):
                errors.append(
                    f"marksAndNumbers must include BATCH/PROD/EXP lines for marksArchetype='batch_prod_exp_dates'; got {mks!r}"
                )
            elif req.marksArchetype == "order_supplier_ref" and not any(
                re.search(
                    r"\b(?:PO|P\.?O\.?|ORDER|ITEM|STYLE|MODEL|ART|ARTICLE|SKU|LOT|CONTRACT|REF|NO\.?)\b",
                    m,
                    re.I,
                )
                for m in mks
            ):
                errors.append(
                    f"marksAndNumbers must include PO/ORDER/ITEM/MODEL/REF line for marksArchetype='order_supplier_ref'; got {mks!r}"
                )
            elif req.marksArchetype == "as_per_ref" and (
                len(mks) != 1 or not re.search(r"\bAS\s+(?:PER|ADDRESSED)\b", mks[0], re.I)
            ):
                errors.append(
                    f"marksAndNumbers must be 1 'AS PER ...' / 'AS ADDRESSED' line for marksArchetype='as_per_ref'; got {mks!r}"
                )
            elif req.marksArchetype == "label_like_stencil" and len(mks) < 2:
                errors.append(
                    f"marksAndNumbers must have >=2 stencil lines for marksArchetype='label_like_stencil'; got {mks!r}"
                )
            elif req.marksArchetype in ("long_export_stencil", "multi_lot_pairs") and len(mks) < 5:
                errors.append(
                    f"marksAndNumbers must have >=5 lines for marksArchetype={req.marksArchetype!r}; got {len(mks)}"
                )
            shipment_dt: date | None = None
            if req.shippedOnBoardDate:
                try:
                    shipment_dt = date.fromisoformat(req.shippedOnBoardDate)
                except ValueError:
                    shipment_dt = None
            for mk in mks:
                if not (2 <= len(mk) <= 50):
                    errors.append(f"marksAndNumbers line length {len(mk)} outside [2, 50]: {mk!r}")
                if shipment_dt is not None and _production_after(mk, shipment_dt):
                    errors.append(
                        f"marksAndNumbers production date is after shippedOnBoardDate {req.shippedOnBoardDate}: {mk!r}"
                    )
                if _NO_MARKS_RE.fullmatch(mk):
                    errors.append(f"substantive marksAndNumbers cannot be no-marks token: {mk!r}")
                if _ISO_CTR_RE.search(mk) or re.search(r"\bSEAL\b", mk, re.I):
                    errors.append(f"marksAndNumbers contains container/seal token: {mk!r}")
                if _CARGO_BOILERPLATE.search(mk):
                    errors.append(
                        f"marksAndNumbers contains carrier boilerplate token (e.g. STC/SLAC) forbidden by R35 schema: {mk!r}"
                    )
                mk_brand = _has_forbidden_brand(mk)
                if mk_brand:
                    errors.append(f"marksAndNumbers leaks forbidden carrier brand {mk_brand!r}: {mk!r}")
                if not allow_egypt and (
                    _EGYPT_CORRIDOR_RE.search(mk) or re.search(r"\b(?:EGYPT|CAIRO|ALEXANDRIA)\b", mk, re.I)
                ):
                    errors.append(f"marksAndNumbers leaks Egypt on non-Egypt doc: {mk!r}")
                if not req.allowOriginMark:
                    if _MARK_ORIGIN_RE.search(mk):
                        errors.append(f"marksAndNumbers has MADE IN/ORIGIN while allowOriginMark=false: {mk!r}")
                    orig_cc_k = next(
                        (k for k, v in TRADING_COUNTRY_NAMES.items() if v.upper() == req.originCountry.upper()),
                        "",
                    )
                    if _address_mentions_country(mk, orig_cc_k, req.originCountry):
                        errors.append(
                            f"marksAndNumbers mentions origin country {req.originCountry!r} while allowOriginMark=false: {mk!r}"
                        )
                else:
                    m_orig = re.search(r"\bMADE\s+IN\s+([A-Z .]+)$", mk.upper())
                    if m_orig:
                        found_c = m_orig.group(1).strip()
                        orig_cc_matches = _address_mentions_country(
                            found_c,
                            next(
                                (k for k, v in TRADING_COUNTRY_NAMES.items() if v.upper() == req.originCountry.upper()),
                                "",
                            ),
                            req.originCountry,
                        )
                        if not orig_cc_matches:
                            errors.append(
                                f"marksAndNumbers MADE IN {found_c!r} contradicts originCountry {req.originCountry!r}"
                            )
            if req.allowOriginMark:
                orig_cc_k = next(
                    (k for k, v in TRADING_COUNTRY_NAMES.items() if v.upper() == req.originCountry.upper()),
                    "",
                )
                if not any(_address_mentions_country(mk, orig_cc_k, req.originCountry) for mk in mks):
                    errors.append(
                        f"marksAndNumbers must include origin {req.originCountry!r} (e.g. MADE IN {req.originCountry}) when allowOriginMark=true: {mks!r}"
                    )
    elif out.marksAndNumbers is not None:
        errors.append(f"marksAndNumbers must be null when marksMode={req.marksMode!r}")

    # 5. Handling Instructions checks (strict Section 17.5!)
    if req.handlingCount > 0:
        his = out.handlingInstructions
        if not his or len(his) != req.handlingCount:
            errors.append(
                f"handlingInstructions must have exactly {req.handlingCount} items; got {his!r}"
            )
        else:
            vent_cnt = 0
            hum_cnt = 0
            for h_idx, hi in enumerate(his):
                if not (4 <= len(hi) <= 125):
                    errors.append(f"handlingInstructions item length {len(hi)} outside [4, 125]: {hi!r}")
                if _FORBIDDEN_HANDLING_RE.search(hi):
                    errors.append(f"handlingInstructions violates Section 17.5 forbidden term: {hi!r}")
                if _CARGO_BOILERPLATE.search(hi):
                    errors.append(f"handlingInstructions contains carrier boilerplate forbidden by R35 schema: {hi!r}")
                if h_idx < len(req.handlingArchetypes):
                    arch = req.handlingArchetypes[h_idx]
                    arch_pat = _HANDLING_ARCHETYPE_PATTERNS.get(arch)
                    if arch_pat is not None and not arch_pat.search(hi):
                        errors.append(
                            f"handlingInstructions[{h_idx}]={hi!r} does not match requested archetype={arch!r}"
                        )
                    if arch == "reefer_vent_open" and re.search(r"\bCLOSED\b", hi, re.I):
                        errors.append(
                            f"handlingInstructions[{h_idx}]={hi!r} says CLOSED for archetype='reefer_vent_open'"
                        )
                hi_u = hi.upper()
                if "VENT" in hi_u:
                    vent_cnt += 1
                if "HUMID" in hi_u or " RH" in hi_u:
                    hum_cnt += 1
            if vent_cnt >= 2:
                errors.append(f"handlingInstructions has conflicting multiple ventilation directives: {his!r}")
            if hum_cnt >= 2:
                errors.append(f"handlingInstructions has conflicting multiple humidity directives: {his!r}")
    elif out.handlingInstructions is not None:
        errors.append("handlingInstructions must be null when handlingCount=0")

    return out, errors


def apply_r35_linguistic_output(
    scenario: Mapping[str, Any],
    render_meta: Mapping[str, Any],
    ling: R35LinguisticOutput,
    *,
    doc_seed: int,
) -> dict[str, Any]:
    """Merge a validated `R35LinguisticOutput` into a deep copy of `scenario` cleanly."""
    out_sc = copy.deepcopy(dict(scenario))
    tgt = out_sc["target"]
    opts = out_sc["render_options"]
    ctx = render_meta.get("linguistic_context") or {}

    # 1. Goods description lines (preserve exact per-line boundaries for stacked/HS-interleaved rendering!)
    rng_q = random.Random(doc_seed ^ 0x51554952)
    goods = tgt["goodsItemDetails"][0]
    raw_desc_lines = [ln.strip() for ln in ling.goodsDescriptionLines if ln and ln.strip()]
    if len(raw_desc_lines) == 1:
        quirked_desc_lines = [_apply_verbatim_desc_quirk(raw_desc_lines[0], rng_q)]
    else:
        q_idx = rng_q.randrange(len(raw_desc_lines))
        quirked_desc_lines = [
            (_apply_verbatim_desc_quirk(ln, rng_q) if i_ln == q_idx else ln)
            for i_ln, ln in enumerate(raw_desc_lines)
        ]
    if goods.get("description") is not None:
        opts["goods_description_lines"] = quirked_desc_lines
        goods["description"] = " ".join(quirked_desc_lines)
    else:
        opts["goods_description_lines"] = []
    if (
        str(ctx.get("marks_mode")) == "substantive"
        and (not bool(ctx.get("preserve_deterministic_marks")))
        and ling.marksAndNumbers
    ):
        goods["marksAndNumbers"] = list(ling.marksAndNumbers)
    if int(ctx.get("handling_count") or 0) > 0 and ling.handlingInstructions:
        goods["handlingInstructions"] = list(ling.handlingInstructions)

    # 2. Carrier name + synchronized HQ & corporate footer distractors (NEVER overwrite preserved Large-Carrier HQ!)
    if (not bool(ctx.get("preserve_carrier_name"))) and ling.carrierName and (tgt.get("transport") or {}).get("carrierName"):
        tgt["transport"]["carrierName"] = ling.carrierName
        rng_c = random.Random(doc_seed ^ 0xCA771E7)
        upd_carrier = {
            "name": ling.carrierName,
            "hq_city": str(ctx.get("carrier_hq_city") or "ROTTERDAM"),
            "hq_country": str(ctx.get("carrier_hq_country") or "NETHERLANDS"),
        }
        if opts.get("carrier_hq_line"):
            opts["carrier_hq_line"] = sample_carrier_hq_distractor(upd_carrier, rng_c)
        if opts.get("footer_corporate_lines"):
            opts["footer_corporate_lines"] = sample_carrier_corporate_footer(
                upd_carrier,
                str(ctx.get("pol_name") or "SHANGHAI"),
                str(ctx.get("orig_cc") or "CN"),
                rng_c,
            )
        if opts.get("footer_carrier_contact"):
            opts["footer_carrier_contact"] = sample_carrier_footer_contact(upd_carrier, rng_c)
        if opts.get("carrier_office_distractor_lines"):
            co_cap, co_lines = sample_carrier_local_office_distractor(
                upd_carrier,
                str(ctx.get("pol_name") or "SHANGHAI"),
                str(ctx.get("orig_cc") or "CN"),
                rng_c,
            )
            opts["carrier_office_distractor_cap"] = co_cap
            opts["carrier_office_distractor_lines"] = co_lines
    elif not (tgt.get("transport") or {}).get("carrierName"):
        # Hard invariant: unbranded/carrierName=None docs must NEVER carry corporate carrier footers!
        opts["show_carrier_hq_distractor"] = False
        opts["carrier_hq_line"] = ""
        opts["footer_corporate_lines"] = []
        opts["footer_carrier_contact"] = ""
        opts["carrier_office_distractor_cap"] = ""
        opts["carrier_office_distractor_lines"] = []

    # 3. Parties (preserving exact contact cardinality, deterministic phones/faxes, partyIdentifiers & country!)
    by_role = {p.role: p for p in ling.parties}
    pts = tgt["parties"]

    def _merge_party_obj(
        p_obj: dict[str, Any],
        gen: GeneratedPartyText,
        *,
        addr_override: str | None = None,
        role_rng: random.Random | None = None,
        preserve_name: bool = False,
    ) -> None:
        if not preserve_name and p_obj.get("name") is not None:
            p_obj["name"] = gen.name
        # Preserve addressless (name-only) shippers cleanly!
        if p_obj.get("addressLine") is not None:
            p_obj["addressLine"] = addr_override if addr_override is not None else gen.addressLine
        cd = p_obj.get("contactDetails")
        if isinstance(cd, dict):
            if "contactName" in cd and gen.contactName:
                # contactNameStyle in the LLM request is the single source of truth (no redundant Mr./Ms. injection)
                cd["contactName"] = gen.contactName
            if "emailAddresses" in cd:
                n_em = len(cd["emailAddresses"])
                if len(gen.emailAddresses) < n_em:
                    raise ValueError(f"Insufficient generated emails for {gen.role}: need {n_em}")
                cd["emailAddresses"] = list(gen.emailAddresses[:n_em])
            if "websiteUrls" in cd:
                n_wb = len(cd["websiteUrls"])
                if len(gen.websiteUrls) < n_wb:
                    raise ValueError(f"Insufficient generated websites for {gen.role}: need {n_wb}")
                cd["websiteUrls"] = list(gen.websiteUrls[:n_wb])

    quirked_addr_by_role: dict[str, str] = {}
    role_rng_by_role: dict[str, random.Random] = {}
    for role_k, gen_p in by_role.items():
        r_role = random.Random(_stable_role_seed(doc_seed, role_k, 0x51554952))
        quirked_addr_by_role[role_k] = _apply_verbatim_address_quirk(gen_p.addressLine, r_role)
        role_rng_by_role[role_k] = r_role

    preserve_da_name = bool(ctx.get("preserve_delivery_agent_name"))
    preserve_cng_name = bool(ctx.get("preserve_consignee_name"))
    for role_k in ("shipper", "consignee", "deliveryAgent", "forwardingAgent", "consolidator"):
        if isinstance(pts.get(role_k), dict) and role_k in by_role:
            _merge_party_obj(
                pts[role_k],
                by_role[role_k],
                addr_override=quirked_addr_by_role[role_k],
                role_rng=role_rng_by_role[role_k],
                preserve_name=bool(
                    (role_k == "deliveryAgent" and preserve_da_name)
                    or (role_k == "consignee" and preserve_cng_name)
                ),
            )

    notify_list = pts.get("notifyParties") or []
    notify_mode = str(ctx.get("notify_mode") or "none")
    if notify_list and isinstance(notify_list[0], dict) and not notify_list[0].get("sameAs"):
        if notify_mode == "repeated_consignee" and "consignee" in by_role:
            _merge_party_obj(
                notify_list[0],
                by_role["consignee"],
                addr_override=quirked_addr_by_role["consignee"],
                role_rng=role_rng_by_role["consignee"],
            )
            # Never leave an orphaned country on repeated notify if consignee omitted its country/address.
            if not (pts.get("consignee") or {}).get("country") and notify_list[0].get("addressLine"):
                notify_list[0].pop("country", None)
        elif "notify" in by_role:
            _merge_party_obj(
                notify_list[0],
                by_role["notify"],
                addr_override=quirked_addr_by_role["notify"],
                role_rng=role_rng_by_role["notify"],
            )
    if (
        len(notify_list) >= 2
        and isinstance(notify_list[1], dict)
        and not notify_list[1].get("sameAs")
        and "notify2" in by_role
    ):
        _merge_party_obj(
            notify_list[1],
            by_role["notify2"],
            addr_override=quirked_addr_by_role["notify2"],
            role_rng=role_rng_by_role["notify2"],
        )

    out_sc["target"] = order_r35_target(normalize_target_winansi(tgt))
    return out_sc


# ---------------------------------------------------------------------------
# Async OpenRouter Client, Resumable Cache, and Exact Cost Accounting
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class LinguisticBatchStats:
    model: str
    reasoning_effort: str
    prompt_version: str
    n_docs: int = 0
    n_cached: int = 0
    n_api_calls: int = 0
    n_retries: int = 0
    n_validation_retries: int = 0
    n_transport_retries: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_cost_usd: float = 0.0
    wall_seconds: float = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        denom = max(1, self.n_docs)
        cost_per_doc = self.total_cost_usd / denom
        return {
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "prompt_version": self.prompt_version,
            "n_docs": self.n_docs,
            "n_cached": self.n_cached,
            "n_fresh_generated": max(0, self.n_docs - self.n_cached),
            "n_api_calls": self.n_api_calls,
            "n_retries": self.n_retries,
            "n_validation_retries": self.n_validation_retries,
            "n_transport_retries": self.n_transport_retries,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "avg_prompt_tokens_per_doc": round(self.prompt_tokens / denom, 1),
            "avg_completion_tokens_per_doc": round(self.completion_tokens / denom, 1),
            "avg_reasoning_tokens_per_doc": round(self.reasoning_tokens / denom, 1),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "cost_per_doc_usd": round(cost_per_doc, 6),
            "projected_500_docs_usd": round(cost_per_doc * 500.0, 4),
            "projected_2200_refresh_usd": round(cost_per_doc * 2200.0, 4),
            "projected_11000_raw_10k_clean_usd": round(cost_per_doc * 11000.0, 4),
            "wall_seconds": round(self.wall_seconds, 2),
        }


def _extract_json_dict(raw_content: str) -> dict[str, Any]:
    s = str(raw_content or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"No JSON object found in response: {s[:240]!r}")
    obj = json.loads(s[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
    return obj


def _extract_usage_fields(body: Mapping[str, Any]) -> tuple[int, int, int, float]:
    usage = body.get("usage") or {}
    p_tok = int(usage.get("prompt_tokens") or 0)
    c_tok = int(usage.get("completion_tokens") or 0)
    comp_det = usage.get("completion_tokens_details") or {}
    r_tok = int(comp_det.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0)
    cost = float(usage.get("cost") or 0.0)
    return p_tok, c_tok, r_tok, cost


def _build_reasoning_param(effort: str) -> dict[str, Any]:
    eff = effort.strip().lower()
    if eff in ("none", "off", "false", "disabled"):
        return {"effort": "none", "exclude": True}
    return {"effort": eff}


async def _complete_one_doc_async(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    req: R35LinguisticRequest,
    *,
    api_key: str,
    model: str,
    reasoning_effort: str,
    temperature: float,
    max_tokens: int,
    max_attempts: int,
    use_strict_schema: bool,
) -> tuple[R35LinguisticOutput, dict[str, Any]]:
    schema_obj = _strict_output_json_schema()
    response_format: dict[str, Any] = (
        {
            "type": "json_schema",
            "json_schema": {
                "name": "r35_bl_linguistics",
                "strict": True,
                "schema": schema_obj,
            },
        }
        if use_strict_schema
        else {"type": "json_object"}
    )
    user_payload = json.dumps(req.model_dump(mode="json"), ensure_ascii=True, separators=(",", ":"))
    sys_msg: dict[str, Any] = (
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
        if model.startswith("anthropic/")
        else {"role": "system", "content": SYSTEM_PROMPT}
    )
    messages: list[dict[str, Any]] = [
        sys_msg,
        {"role": "user", "content": user_payload},
    ]

    meta = {
        "api_calls": 0,
        "validation_retries": 0,
        "transport_retries": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "cost_usd": 0.0,
    }
    last_err = "unknown error"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/document-parsing-r35",
        "X-Title": "DocumentParsing R35 Coupled LLM Linguistics",
    }

    eff_max_tokens = (
        max(max_tokens, 3600)
        if reasoning_effort.strip().lower() in ("medium", "high")
        else max_tokens
    )
    for attempt in range(1, max_attempts + 1):
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": eff_max_tokens,
            "reasoning": _build_reasoning_param(reasoning_effort),
            "response_format": response_format,
            "usage": {"include": True},
            "messages": messages,
        }
        # Anthropic extended thinking rejects non-1.0 temperature; omit temperature for Anthropic reasoning models
        if not (
            model.startswith("anthropic/")
            and reasoning_effort.strip().lower() not in ("none", "off", "false", "disabled")
        ):
            payload["temperature"] = temperature
        try:
            async with sem:
                resp = await client.post(OPENROUTER_CHAT_URL, headers=headers, json=payload)
            meta["api_calls"] += 1
            if resp.status_code in (429, 500, 502, 503, 504):
                meta["transport_retries"] += 1
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                await asyncio.sleep(min(20.0, 1.5 * (2 ** (attempt - 1))))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"OpenRouter HTTP {resp.status_code} on seed={req.docSeed}: {resp.text[:400]}")
            body = resp.json()
            if body.get("error"):
                meta["transport_retries"] += 1
                last_err = f"OpenRouter error body: {body['error']}"
                await asyncio.sleep(min(15.0, 1.5 * attempt))
                continue
            p_tok, c_tok, r_tok, cost = _extract_usage_fields(body)
            meta["prompt_tokens"] += p_tok
            meta["completion_tokens"] += c_tok
            meta["reasoning_tokens"] += r_tok
            meta["cost_usd"] += cost

            choice_msg = body["choices"][0]["message"]
            raw_content = choice_msg.get("content") or ""
            try:
                parsed_dict = _extract_json_dict(raw_content)
                parsed_out = R35LinguisticOutput.model_validate(parsed_dict)
            except (json.JSONDecodeError, ValueError) as parse_exc:
                meta["validation_retries"] += 1
                last_err = f"Schema/JSON parse error: {parse_exc}"
                messages.append({"role": "assistant", "content": raw_content[:2500]})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your output failed JSON schema validation: {parse_exc}\n"
                            "Return ONLY a strictly valid JSON object matching the exact schema "
                            "(marksAndNumbers and handlingInstructions must be string arrays or null)."
                        ),
                    }
                )
                continue
            clean_out, val_errors = validate_r35_linguistic_output(req, parsed_out)
            if not val_errors:
                return clean_out, meta

            meta["validation_retries"] += 1
            last_err = "; ".join(val_errors[:5])
            # Accumulate retry history (bounded to max_attempts, never silent fallback!) so the model
            # never ping-pongs between two constraints across retries.
            messages.append({"role": "assistant", "content": raw_content[:2500]})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your JSON failed deterministic validation on these exact issues:\n- "
                        + "\n- ".join(val_errors[:8])
                        + "\nReturn a corrected strict JSON object fixing ALL listed issues while keeping all prior constraints satisfied."
                    ),
                }
            )
        except (TimeoutError, httpx.HTTPError, KeyError) as exc:
            meta["transport_retries"] += 1
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_attempts:
                await asyncio.sleep(min(15.0, 1.5 * attempt))

    raise RuntimeError(
        f"R35 LLM linguistic completion failed after {max_attempts} attempts for docSeed={req.docSeed} "
        f"(model={model}): {last_err}"
    )


def _load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if not cache_path.is_file():
        return cached
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row.get("cache_key") or "")
            if key and isinstance(row.get("output"), dict):
                cached[key] = row
    return cached


async def _run_batch_async(
    requests_seq: Sequence[R35LinguisticRequest],
    *,
    api_key: str,
    model: str,
    reasoning_effort: str,
    concurrency: int,
    temperature: float,
    max_tokens: int,
    max_attempts: int,
    use_strict_schema: bool,
    cache_path: Path | None,
) -> tuple[list[R35LinguisticOutput], LinguisticBatchStats]:
    t0 = time.perf_counter()
    stats = LinguisticBatchStats(
        model=model,
        reasoning_effort=reasoning_effort,
        prompt_version=PROMPT_VERSION,
        n_docs=len(requests_seq),
    )
    cached_map = _load_cache(cache_path) if cache_path is not None else {}
    outputs: list[R35LinguisticOutput | None] = [None] * len(requests_seq)
    pending: list[tuple[int, str, R35LinguisticRequest]] = []

    for idx, req in enumerate(requests_seq):
        req_sig = hashlib.sha256(
            json.dumps(
                {
                    "hs": req.hsCodes,
                    "ukgt": req.ukgtConcept,
                    "desc_style": req.descriptionStyle,
                    "desc_lines": req.descriptionLineCount,
                    "desc_punct": req.descriptionPunctStyle,
                    "orig_desc": req.embedOriginInDesc,
                    "car_wb": req.carrierWordBucket,
                    "dg": req.dangerousGoods,
                    "mk": req.marksArchetype,
                    "mk_n": req.marksLineCount,
                    "han": req.handlingArchetypes,
                    "roles": [
                        (p.role, p.countryCode, p.city, p.nameLengthBucket, p.addressLengthBucket)
                        for p in req.parties
                    ],
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:10]
        c_key = f"{req.docSeed}:{PROMPT_VERSION}:{model}:{reasoning_effort}:{req_sig}"
        hit = cached_map.get(c_key)
        if hit is not None:
            parsed = R35LinguisticOutput.model_validate(hit["output"])
            clean_out, errs = validate_r35_linguistic_output(req, parsed)
            if not errs:
                outputs[idx] = clean_out
                stats.n_cached += 1
                u_hit = hit.get("usage") or {}
                stats.n_api_calls += int(u_hit.get("api_calls") or 1)
                stats.n_validation_retries += int(u_hit.get("validation_retries") or 0)
                stats.n_transport_retries += int(u_hit.get("transport_retries") or 0)
                stats.n_retries += int(u_hit.get("validation_retries") or 0) + int(
                    u_hit.get("transport_retries") or 0
                )
                stats.prompt_tokens += int(u_hit.get("prompt_tokens") or 0)
                stats.completion_tokens += int(u_hit.get("completion_tokens") or 0)
                stats.reasoning_tokens += int(u_hit.get("reasoning_tokens") or 0)
                stats.total_cost_usd += float(u_hit.get("cost_usd") or 0.0)
                continue
        pending.append((idx, c_key, req))

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)

    done_fresh = 0
    total_fresh = len(pending)
    if pending:
        sem = asyncio.Semaphore(max(1, concurrency))
        limits = httpx.Limits(
            max_connections=max(16, concurrency * 2),
            max_keepalive_connections=max(8, concurrency),
        )
        timeout = httpx.Timeout(connect=20.0, read=120.0, write=30.0, pool=30.0)
        cache_fh = cache_path.open("a", encoding="utf-8") if cache_path is not None else None
        try:
            async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:

                async def _worker(
                    item: tuple[int, str, R35LinguisticRequest],
                ) -> tuple[int, str, R35LinguisticOutput, dict[str, Any]]:
                    idx_i, key_i, req_i = item
                    res_out, res_meta = await _complete_one_doc_async(
                        client,
                        sem,
                        req_i,
                        api_key=api_key,
                        model=model,
                        reasoning_effort=reasoning_effort,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        max_attempts=max_attempts,
                        use_strict_schema=use_strict_schema,
                    )
                    return idx_i, key_i, res_out, res_meta

                async def _record_result(
                    idx_i: int, key_i: str, res_out: R35LinguisticOutput, res_meta: dict[str, Any]
                ) -> None:
                    nonlocal done_fresh
                    outputs[idx_i] = res_out
                    done_fresh += 1
                    stats.n_api_calls += int(res_meta["api_calls"])
                    stats.n_validation_retries += int(res_meta["validation_retries"])
                    stats.n_transport_retries += int(res_meta["transport_retries"])
                    stats.n_retries += int(res_meta["validation_retries"]) + int(
                        res_meta["transport_retries"]
                    )
                    stats.prompt_tokens += int(res_meta["prompt_tokens"])
                    stats.completion_tokens += int(res_meta["completion_tokens"])
                    stats.reasoning_tokens += int(res_meta["reasoning_tokens"])
                    stats.total_cost_usd += float(res_meta["cost_usd"])
                    if cache_fh is not None:
                        cache_fh.write(
                            json.dumps(
                                {
                                    "cache_key": key_i,
                                    "docSeed": requests_seq[idx_i].docSeed,
                                    "model": model,
                                    "reasoning_effort": reasoning_effort,
                                    "usage": res_meta,
                                    "output": res_out.model_dump(mode="json"),
                                },
                                ensure_ascii=True,
                            )
                            + "\n"
                        )
                        cache_fh.flush()
                    if done_fresh % max(1, min(25, total_fresh // 4 or 1)) == 0 or done_fresh == total_fresh:
                        elap = time.perf_counter() - t0
                        print(
                            f"  [LLM] {done_fresh:4d}/{total_fresh} fresh (cached={stats.n_cached}) | "
                            f"cost=${stats.total_cost_usd:.4f} | val_retries={stats.n_validation_retries} "
                            f"net_retries={stats.n_transport_retries} | {elap:.1f}s",
                            flush=True,
                        )

                # Prime provider prefix cache with 1 single request before launching concurrent wave
                work_items = list(pending)
                if len(work_items) >= 8 and stats.n_cached == 0:
                    first_item = work_items.pop(0)
                    f_idx, f_key, f_out, f_meta = await _worker(first_item)
                    await _record_result(f_idx, f_key, f_out, f_meta)

                tasks = [asyncio.create_task(_worker(item)) for item in work_items]
                try:
                    for fut in asyncio.as_completed(tasks):
                        idx_i, key_i, res_out, res_meta = await fut
                        await _record_result(idx_i, key_i, res_out, res_meta)
                finally:
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            if cache_fh is not None:
                cache_fh.close()

    stats.wall_seconds = time.perf_counter() - t0
    final_outputs: list[R35LinguisticOutput] = []
    for idx, item_out in enumerate(outputs):
        if item_out is None:
            raise RuntimeError(f"Missing LLM linguistic output for index {idx}")
        final_outputs.append(item_out)
    return final_outputs, stats


def complete_r35_linguistics_batch(
    specs: Sequence[tuple[int, Mapping[str, Any], Mapping[str, Any]]],
    *,
    model: str = DEFAULT_LLM_MODEL,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    concurrency: int = 24,
    temperature: float = 0.85,
    max_tokens: int = 3600,
    max_attempts: int = 5,
    use_strict_schema: bool = True,
    cache_path: Path | None = None,
    summary_path: Path | None = None,
) -> tuple[list[dict[str, Any]], LinguisticBatchStats]:
    """Run coupled LLM linguistic completion over `(doc_seed, scenario, render_meta)` specs.

    Returns `(updated_scenarios, LinguisticBatchStats)` and persists exact cache & cost summary.
    """
    api_key = load_openrouter_api_key()
    requests_seq = [
        build_linguistic_request(doc_seed, scenario, render_meta)
        for doc_seed, scenario, render_meta in specs
    ]
    outputs, stats = asyncio.run(
        _run_batch_async(
            requests_seq,
            api_key=api_key,
            model=model,
            reasoning_effort=reasoning_effort,
            concurrency=concurrency,
            temperature=temperature,
            max_tokens=max_tokens,
            max_attempts=max_attempts,
            use_strict_schema=use_strict_schema,
            cache_path=cache_path,
        )
    )
    updated_scenarios = [
        apply_r35_linguistic_output(scenario, render_meta, ling_out, doc_seed=doc_seed)
        for (doc_seed, scenario, render_meta), ling_out in zip(specs, outputs, strict=True)
    ]
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(stats.to_summary_dict(), indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
    return updated_scenarios, stats
