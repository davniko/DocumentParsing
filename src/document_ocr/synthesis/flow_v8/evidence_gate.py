"""Hardened post-OCR Gate-0 evidence audit for Flow V8 / R35 synthetic documents.

Verifies semantic and physical evidence directly on the post-OCR `pages_obj` consumed by
the extractor (zero reliance on Clerk internals):
  1. `serviceMode` (`loadMode`, `originHandover`, `destinationHandover`) witnessed outside
     legal boilerplate.
  2. `numberOfOriginals` witnessed with matching value near an originals caption/phrase and
     zero direct contradiction.
  3. Weight & volume units (`grossWeight`, `netWeight`, `volume`, `verifiedGrossMass`) backed
     by a matching unit alias (inline or verified cargo column header).
  4. Per-container `equipmentIdentifier` and `(sizeCategory, typeCategory)` witnesses on the
     same page.
  5. `freight.paymentArrangement` non-contradiction (zero fabricated `PREPAID`/`COLLECT`
     when arrangement is absent; zero opposite-polarity mismatch).
  6. `partyIdentifiers` completeness and non-swapped explicit owner prefixes.
  7. Finalized `PAGE k OF N` counter consistency against actual page count `N`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from document_ocr.synthesis.direct_layout.open_vocab_entities import TRADING_COUNTRY_NAMES

_ALNUM_RE = re.compile(r"[^a-z0-9]+")

_LEGAL_BOILERPLATE_RE = re.compile(
    r"(?:TERMS\s+AND\s+CONDITIONS\s+OF\s+CARRIAGE|CLAUSE\s+PARAMOUNT|"
    r"HAGUE[- ]VISBY|YORK[- ]ANTWERP|MULTIPLE\s+BILLS\s+OF\s+LADING|"
    r"PORT[- ]TO[- ]PORT\s+AND\s+MULTIMODAL\s+LIABILITY|"
    r"BOTH[- ]TO[- ]BLAME\s+COLLISION|HIMALAYA\s+PROTECTION|"
    r"GENERAL\s+AVERAGE\s+SHALL\s+BE\s+ADJUSTED|"
    r"RECEIVED\s+BY\s+THE\s+CARRIER\s+FROM\s+THE\s+SHIPPER\s+IN\s+APPARENT|"
    r"IN\s+WITNESS\s+WHEREOF|ONE\s+OF\s+WHICH\s+BEING\s+ACCOMPLISHED|"
    r"NUMBER\s+OF\s+ORIGINALS?\s+(?:BILLS?\s+OF\s+LADING\s+)?(?:ISSUED\s+IS\s+)?"
    r"(?:SHOWN|STATED|SPECIFIED|INDICATED)\s+ON\s+(?:THE\s+)?FACE|"
    r"ONE\s+ORIGINAL,?\s+(?:DULY\s+ENDORSED,?\s+)?MUST\s+BE\s+SURRENDERED|"
    r"UPON\s+(?:SURRENDER|PRESENTATION)\s+OF\s+(?:ANY\s+)?ONE\s+(?:DULY\s+ENDORSED\s+)?ORIGINAL|"
    r"WHEN\s+ONE\s+(?:ORIGINAL\s+)?IS\s+ACCOMPLISHED|"
    r"ACCOMPLISH(?:MENT\s+OF)?\s+ONE\s+(?:DULY\s+ENDORSED\s+)?ORIGINAL|"
    r"PRESENTATION\s+OF\s+ONE\s+SIGNED\s+ORIGINAL|"
    r"SURRENDER\s+OF\s+(?:ONE|AN?\s+(?:DULY\s+)?ENDORSED)\s+"
    r"(?:DULY\s+ENDORSED\s+)?ORIGINAL|"
    r"CARRIER\s+TARIFF\s*:|MERCHANT\s+WARRANTY\s*:|SUB[- ]CONTRACTING\s*&\s*HIMALAYA|"
    r"PACKAGE\s+LIMITATION\s*:|SHIPPER[- ]PACKED\s+CONTAINERS\s*:|"
    r"EMPTY\s+CONTAINER\s+RETURN\s*:|DEFINITIONS\s+AND\s+INTERPRETATION|"
    r"CARRIER'S\s+TARIFF\s+AND\s+INCORPORATION|WARRANTY\s+OF\s+AUTHORITY|"
    r"VERIFIED\s+GROSS\s+MASS\s*\(SOLAS\s+VGM\)|MATTERS\s+AFFECTING\s+PERFORMANCE)",
    re.IGNORECASE,
)

_LOAD_MODE_PATTERNS: dict[str, re.Pattern[str]] = {
    "FULL_CONTAINER_LOAD": re.compile(
        r"\b(?:FCL(?:\s*[/\-]\s*FCL)?|FULL\s+CONTAINER\s+LOAD)\b", re.IGNORECASE
    ),
    "LESS_THAN_CONTAINER_LOAD": re.compile(
        r"\b(?:LCL(?:\s*[/\-]\s*LCL)?|LESS\s+THAN\s+CONTAINER)\b", re.IGNORECASE
    ),
    "FCL_TO_LCL": re.compile(r"\bFCL\s*(?:[/\-]|TO)\s*LCL\b", re.IGNORECASE),
    "LCL_TO_FCL": re.compile(r"\bLCL\s*(?:[/\-]|TO)\s*FCL\b", re.IGNORECASE),
    "BREAKBULK": re.compile(r"\bBREAK\s*BULK\b", re.IGNORECASE),
}

_HANDOVER_TOKEN_PATTERNS: dict[str, str] = {
    "CONTAINER_YARD": r"(?:CY|CONTAINER\s+YARD)",
    "CONTAINER_FREIGHT_STATION": r"(?:CFS|CONTAINER\s+FREIGHT\s+STATION)",
    "DOOR": r"DOOR",
    "PORT": r"PORT",
    "PIER": r"PIER",
    "RAIL_RAMP": r"(?:RAMP|RAIL\s+RAMP)",
    "FREE_IN": r"(?:FI|FREE\s+IN)",
    "FREE_OUT": r"(?:FO|FREE\s+OUT)",
}

_UNIT_REGEX: dict[str, re.Pattern[str]] = {
    "kilogram": re.compile(r"(?:\b|\d)(?:KGS?|KILOGRAMS?|KILOS?)\b", re.IGNORECASE),
    "metric_tonne": re.compile(
        r"(?:\b|\d)(?:M\.?T\.?|MT|TONS?|TONNES?|METRIC\s+TON(?:NE)?S?)\b", re.IGNORECASE
    ),
    "pound": re.compile(r"(?:\b|\d)(?:LBS?|POUNDS?)\b", re.IGNORECASE),
    "cubic_metre": re.compile(r"(?:\b|\d)(?:CBM|M3|M\^3|CUBIC\s+MET(?:RE|ER)S?)\b", re.IGNORECASE),
    "cubic_foot": re.compile(r"(?:\b|\d)(?:CFT|CU\.?\s*FT\.?|FT3|CUBIC\s+FEET)\b", re.IGNORECASE),
}

_HDR_UNIT_CONTEXT_RE = re.compile(
    r"\b(?:GROSS\s+WEIGHT|WEIGHT|WT\s*/\s*MEAS|MEASUREMENT|VOLUME)\b", re.IGNORECASE
)

_NUM_WORDS: dict[int, str] = {
    0: "ZERO",
    1: "ONE",
    2: "TWO",
    3: "THREE",
    4: "FOUR",
    5: "FIVE",
}
_WORD_TO_NUM: dict[str, int] = {v: k for k, v in _NUM_WORDS.items()}

_ORIG_CAPTION_RE = re.compile(
    r"\b(?:NO\.?\s*OF\s*ORIG|NUMBER\s+OF\s+ORIGINALS?|ORIGINALS?\s+ISSUED|"
    r"NUMBER\s+OF\s+NEGOTIABLE\s+B/L\s+ISSUED|ORIGINAL\s+B/LS?|NO\.?\s*OF\s*ORIGINALS?)\b",
    re.IGNORECASE,
)

# The signed count can precede its heading on the same line. Restrict the
# match to the printed box so a clause index or a page ratio cannot qualify.
_ORIG_BRACKET_RE = re.compile(
    r"^\s*\[\s*([0-9]{1,2})\s*\]\s*ORIGINAL\s+BILLS?(?:\(S\))?\s*OF(?:\s*LADING)?\s*$",
    re.IGNORECASE,
)

_PREPAID_DECL_RE = re.compile(r"\bFREIGHT\s+PREPAID\b", re.IGNORECASE)
_COLLECT_DECL_RE = re.compile(r"\bFREIGHT\s+COLLECT\b", re.IGNORECASE)
_MONEY_RE = re.compile(r"\b\d{1,3}(?:,\d{3})*\.\d{2}\b")

_PAGE_COUNTER_RE = re.compile(r"\bPAGE\s+(\d+)\s+OF\s+(\d+)\b", re.IGNORECASE)

_PAIRED_SIZE_TYPE_FALLBACK_RE: dict[tuple[str | None, str | None], re.Pattern[str]] = {
    ("TWENTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE"): re.compile(
        r"\b(?:20\s*['\"]?\s*(?:GP|DV|DC|ST|SD86|STANDARD(?!\s+(?:REEFER|REFRIGERATED|TANK|OPEN\s+TOP)\b)|DRY(?:\s+VAN|\s+8[X'\"]?6|(?!\s*(?:9[X'\"]?6|HI-?CUBE|HIGH\s+CUBE|HC|HQ|BULK)))|X\s*8[X'\"]?6)|22\s*G[01])\b",
        re.IGNORECASE,
    ),
    ("TWENTY_FOOT_HIGH_CUBE", "GENERAL_PURPOSE"): re.compile(
        r"\b(?:HC20|20\s*['\"]?\s*(?:HC|HQ|SD96|HIGH\s+CUBE(?!\s+REFRIGERATED\b)|DRY\s+HI-?CUBE|DRY\s+9[X'\"]?6|X\s*9[X'\"]?6)|25\s*G[01])\b",
        re.IGNORECASE,
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE"): re.compile(
        r"\b(?:40\s*['\"]?\s*(?:GP|DV|DC|ST|SD86|STANDARD(?!\s+(?:REEFER|REFRIGERATED|TANK|OPEN\s+TOP)\b)|DRY(?:\s+VAN|\s+8[X'\"]?6|(?!\s*(?:9[X'\"]?6|HI-?CUBE|HIGH\s+CUBE|HC|HQ|BULK)))|X\s*8[X'\"]?6)|42\s*G[01])\b",
        re.IGNORECASE,
    ),
    ("FORTY_FOOT_HIGH_CUBE", "GENERAL_PURPOSE"): re.compile(
        r"\b(?:HC40|40\s*['\"]?\s*(?:HC|HQ|SD96|HIGH\s+CUBE(?!\s+REFRIGERATED\b)|DRY\s+HI-?CUBE|DRY\s+9[X'\"]?6|X\s*9[X'\"]?6)|45\s*G[01])\b",
        re.IGNORECASE,
    ),
    ("FORTY_FIVE_FOOT_HIGH_CUBE", "GENERAL_PURPOSE"): re.compile(
        r"\b(?:HC45|45\s*['\"]?\s*(?:HC|HQ|SD96|HIGH\s+CUBE(?!\s+REFRIGERATED\b)|DRY\s+9[X'\"]?6)|L5\s*G[01])\b",
        re.IGNORECASE,
    ),
    ("TWENTY_FOOT_HIGH_CUBE", "REFRIGERATED"): re.compile(
        r"\b(?:20\s*['\"]?\s*(?:RH|HR|RQ|HC\s+REEFER|HIGH\s+CUBE\s+REFRIGERATED|RF\s+(?:HIGH\s+CUBE|9['\"]6)|REEF(?:ER)?\s+9['\"]?6)|25\s*R[01])\b",
        re.IGNORECASE,
    ),
    ("FORTY_FOOT_HIGH_CUBE", "REFRIGERATED"): re.compile(
        r"\b(?:40\s*['\"]?\s*(?:RH|HR|RQ|HC\s+REEFER|HIGH\s+CUBE\s+REFRIGERATED|RF\s+(?:HIGH\s+CUBE|9['\"]6)|REEF(?:ER)?\s+9['\"]?6|X\s*9['\"]?6\s*\"?\s*REEFER)|45\s*R[01])\b",
        re.IGNORECASE,
    ),
    ("FORTY_FIVE_FOOT_HIGH_CUBE", "REFRIGERATED"): re.compile(
        r"\b(?:45\s*['\"]?\s*(?:RH|HR|RQ|HC\s+REEFER|HIGH\s+CUBE\s+REFRIGERATED|RF\s+(?:HIGH\s+CUBE|9['\"]6)|REEF(?:ER)?\s+9['\"]?6)|L5\s*R[01])\b",
        re.IGNORECASE,
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "REFRIGERATED"): re.compile(
        r"\b(?:40\s*['\"]?\s*(?:RF(?!\s+(?:HIGH\s+CUBE|9['\"]6)\b)|RE|REEFER|REEF\s+8['\"]?6)|42\s*R[01])\b",
        re.IGNORECASE,
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "REFRIGERATED"): re.compile(
        r"\b(?:20\s*['\"]?\s*(?:RF(?!\s+(?:HIGH\s+CUBE|9['\"]6)\b)|RE|REEFER|REEF\s+8['\"]?6)|22\s*R[01])\b",
        re.IGNORECASE,
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "REFRIGERATED_AND_HEATED"): re.compile(
        r"\b(?:20\s*['\"]?\s*RT|22\s*R1)\b", re.IGNORECASE
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "REFRIGERATED_AND_HEATED"): re.compile(
        r"\b(?:40\s*['\"]?\s*RT|42\s*R1)\b", re.IGNORECASE
    ),
    ("TWENTY_FOOT_HIGH_CUBE", "REFRIGERATED_AND_HEATED"): re.compile(r"\b25\s*R1\b", re.IGNORECASE),
    ("FORTY_FOOT_HIGH_CUBE", "REFRIGERATED_AND_HEATED"): re.compile(r"\b45\s*R1\b", re.IGNORECASE),
    ("FORTY_FIVE_FOOT_HIGH_CUBE", "REFRIGERATED_AND_HEATED"): re.compile(
        r"\bL5\s*R1\b", re.IGNORECASE
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "OPEN_TOP"): re.compile(
        r"\b(?:40\s*['\"]?\s*(?:OT|OPEN\s+TOP)|42\s*U[01])\b", re.IGNORECASE
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "OPEN_TOP"): re.compile(
        r"\b(?:20\s*['\"]?\s*(?:OT|OPEN\s+TOP)|22\s*U[01])\b", re.IGNORECASE
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "PLATFORM"): re.compile(
        r"\b(?:40\s*['\"]?\s*(?:FR|PL|FLAT\s*RACK|PLATFORM)|42\s*P0)\b", re.IGNORECASE
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "PLATFORM"): re.compile(
        r"\b(?:20\s*['\"]?\s*(?:FR|PL|FLAT\s*RACK|PLATFORM)|22\s*P0)\b", re.IGNORECASE
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "PLATFORM_FIXED"): re.compile(
        r"\b(?:40\s*['\"]?\s*PF|42\s*P1)\b", re.IGNORECASE
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "PLATFORM_FIXED"): re.compile(
        r"\b(?:20\s*['\"]?\s*PF|22\s*P1)\b", re.IGNORECASE
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "PLATFORM_COLLAPSIBLE"): re.compile(
        r"\b(?:40\s*['\"]?\s*(?:CFR|PC|COLLAPSIBLE\s+FLAT\s*RACK)|42\s*P3)\b", re.IGNORECASE
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "PLATFORM_COLLAPSIBLE"): re.compile(
        r"\b(?:20\s*['\"]?\s*(?:CFR|PC|COLLAPSIBLE\s+FLAT\s*RACK)|22\s*P3)\b", re.IGNORECASE
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "DRY_BULK"): re.compile(
        r"\b(?:20\s*['\"]?\s*(?:DRY\s+BULK|BULK\s+CONTAINER|BK|BU)|22\s*B0)\b", re.IGNORECASE
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "DRY_BULK"): re.compile(
        r"\b(?:40\s*['\"]?\s*(?:DRY\s+BULK|BULK\s+CONTAINER|BK|BU)|42\s*B0)\b", re.IGNORECASE
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "VENTILATED_GENERAL_PURPOSE"): re.compile(
        r"\b(?:20\s*['\"]?\s*(?:VH|VENTILATED)|22\s*V0)\b", re.IGNORECASE
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "VENTILATED_GENERAL_PURPOSE"): re.compile(
        r"\b(?:40\s*['\"]?\s*(?:VH|VENTILATED)|42\s*V0)\b", re.IGNORECASE
    ),
    ("TWENTY_FOOT_HIGH_CUBE", "INSULATED"): re.compile(
        r"\b(?:20\s*['\"]?\s*HC\s*(?:INSULATED|HI)|25\s*H[56])\b", re.IGNORECASE
    ),
    ("FORTY_FOOT_HIGH_CUBE", "INSULATED"): re.compile(
        r"\b(?:40\s*['\"]?\s*HC\s*(?:INSULATED|HI)|45\s*H[56])\b", re.IGNORECASE
    ),
    ("FORTY_FIVE_FOOT_HIGH_CUBE", "INSULATED"): re.compile(
        r"\b(?:45\s*['\"]?\s*HC\s*(?:INSULATED|HI)|L5\s*H[56])\b", re.IGNORECASE
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "INSULATED"): re.compile(
        r"\b(?:40\s*['\"]?\s*(?:INSULATED|HI)|42\s*H[56])\b", re.IGNORECASE
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "INSULATED"): re.compile(
        r"\b(?:20\s*['\"]?\s*(?:INSULATED|HI)|22\s*H[56])\b", re.IGNORECASE
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "PRESSURIZED_TANK"): re.compile(
        r"\b(?:20\s*['\"]?\s*(?:TK|ISO\s+TANK|TANK)|22\s*KL)\b", re.IGNORECASE
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "PRESSURIZED_TANK"): re.compile(
        r"\b(?:40\s*['\"]?\s*(?:TK|ISO\s+TANK|TANK)|42\s*KL)\b", re.IGNORECASE
    ),
}


# The renderer can concatenate a positive count and X directly with the
# size. Preserve the outer boundaries so e.g. a reference AX20DC cannot match.
_COUNTED_SIZE_TYPES = {
    key: re.compile(r"\b0*[1-9][0-9]*X" + pattern.pattern.removeprefix(r"\b"), pattern.flags)
    for key, pattern in _PAIRED_SIZE_TYPE_FALLBACK_RE.items()
}


# Allow the service token to abut GP only when followed by a printed
# pair. Long-form height is paired with an explicit equipment class.
_GP_LENGTHS = {
    **{
        f"{name}_FOOT_STANDARD_HEIGHT": re.compile(
            rf"\b(?:0*[1-9][0-9]*X)?{feet}GP(?=(?:FCL|LCL)/(?:FCL|LCL)\b)", re.I
        )
        for name, feet in (("TWENTY", 20), ("FORTY", 40))
    },
    **{
        f"{name}_FOOT_HIGH_CUBE": re.compile(
            rf"\b(?:0*[1-9][0-9]*X)?{feet}\s+FOOT\s+HIGH\s+CUBE\s+GENERAL\s+PURPOSE\b", re.I
        )
        for name, feet in (("TWENTY", 20), ("FORTY", 40), ("FORTY_FIVE", 45))
    },
}


def _norm_alnum(text: str) -> str:
    return _ALNUM_RE.sub("", text.lower())


def _extract_pages_regions(
    pages_obj: Any,
) -> list[list[tuple[str, tuple[float, float, float, float]]]]:
    """Normalize either `SpatialPages` objects or raw dict `pages` into `(text, box)` lists."""
    pages_list = getattr(pages_obj, "pages", None)
    if pages_list is None:
        pages_list = pages_obj.get("pages", []) if isinstance(pages_obj, Mapping) else pages_obj

    out: list[list[tuple[str, tuple[float, float, float, float]]]] = []
    for pg in pages_list or []:
        regs_raw = getattr(pg, "regions", None)
        if regs_raw is None and isinstance(pg, Mapping):
            regs_raw = pg.get("regions") or []
        pg_w = float(
            getattr(pg, "width", None)
            or (pg.get("width", 1.0) if isinstance(pg, Mapping) else 1.0)
            or 1.0
        )
        pg_h = float(
            getattr(pg, "height", None)
            or (pg.get("height", 1.0) if isinstance(pg, Mapping) else 1.0)
            or 1.0
        )
        pg_items: list[tuple[str, tuple[float, float, float, float]]] = []
        for reg in regs_raw or []:
            if isinstance(reg, dict):
                txt = str(reg.get("text", "")).strip()
                raw_box = reg.get("box")
            else:
                txt = str(
                    getattr(reg, "text", None)
                    or (reg.get("text", "") if isinstance(reg, Mapping) else "")
                ).strip()
                raw_box = getattr(reg, "box", None)
            if not txt:
                continue
            if raw_box is None and (bbox := getattr(reg, "bbox", None)) is not None:
                raw_box = (bbox.x0, bbox.y0, bbox.x1, bbox.y1)
            if raw_box is None and isinstance(reg, Mapping):
                raw_box = reg.get("box") or (0.0, 0.0, 0.0, 0.0)
            if hasattr(raw_box, "x1"):
                bx = (float(raw_box.x1), float(raw_box.y1), float(raw_box.x2), float(raw_box.y2))
            elif isinstance(raw_box, Sequence) and len(raw_box) == 4:
                bx = (float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3]))
            else:
                bx = (0.0, 0.0, 0.0, 0.0)
            # Normalize pixel boxes to [0, 1] when coordinates exceed 1.5
            if max(bx) > 1.5 and pg_w > 1.0 and pg_h > 1.0:
                bx = (bx[0] / pg_w, bx[1] / pg_h, bx[2] / pg_w, bx[3] / pg_h)
            pg_items.append((txt, bx))
        out.append(pg_items)
    return out


def _is_legal_page(page_items: Sequence[tuple[str, tuple[float, float, float, float]]]) -> bool:
    """Identify dedicated reverse-side Terms & Conditions pages (never skipping riders!)."""
    joined = " ".join(t for t, _ in page_items)
    if re.search(
        r"CONTINUATION\s+SHEET|ATTACHED\s+RIDER|CONTAINER\s+SCHEDULE|CARGO\s+SPECIFICATION",
        joined,
        re.IGNORECASE,
    ):
        return False
    # Never classify a page carrying ISO 6346 equipment IDs or cargo weight/measurement table
    # columns as a pure reverse legal terms page.
    if re.search(r"\b[A-Z]{3}[UJZ]\d{7}\b", joined):
        return False
    if re.search(r"\bGROSS\s+WEIGHT\b", joined, re.IGNORECASE) and re.search(
        r"\bMEASUREMENT\b", joined, re.IGNORECASE
    ):
        return False
    if re.search(r"TERMS\s+AND\s+CONDITIONS(?:\s+OF\s+CARRIAGE)?", joined, re.IGNORECASE):
        return len(joined) >= 1200
    legal_hits = len(_LEGAL_BOILERPLATE_RE.findall(joined))
    if legal_hits >= 4 and len(joined) >= 2000:
        return True
    # Catch numbered multi-clause reverse terms sheets lacking the literal boilerplate header
    numbered_clauses = len(re.findall(r"(?:^|\s)\d{1,2}\.\s+[A-Z][A-Za-z&/\-\s]{3,28}[.:]", joined))
    return numbered_clauses >= 5 and legal_hits >= 2 and len(joined) >= 1500


def _size_type_witness_in_text(
    size_cat: str | None,
    type_cat: str | None,
    text: str,
) -> bool:
    """Verify an explicit surface form matching `(size_cat, type_cat)` appears in `text`."""
    key = size_cat, type_cat
    paired_re = _PAIRED_SIZE_TYPE_FALLBACK_RE.get(key)
    if paired_re is not None:
        if paired_re.search(text) or _COUNTED_SIZE_TYPES[key].search(text):
            return True
        if type_cat == "GENERAL_PURPOSE":
            feet = _GP_LENGTHS.get(size_cat)
            if feet is not None:
                return bool(feet.search(text))
        return False
    # Fallback for unusual (size_cat, type_cat) pairs: require explicit size digits + type token
    size_digit = {
        "TWENTY_FOOT_STANDARD_HEIGHT": "20",
        "TWENTY_FOOT_HIGH_CUBE": "20",
        "FORTY_FOOT_STANDARD_HEIGHT": "40",
        "FORTY_FOOT_HIGH_CUBE": "40",
        "FORTY_FIVE_FOOT_HIGH_CUBE": "45",
    }.get(size_cat or "", "")
    if size_digit and not re.search(rf"\b{size_digit}\b", text):
        return False
    if (
        size_cat
        and "HIGH_CUBE" in size_cat
        and not re.search(
            r"\b(?:HC|HQ|HIGH\s+CUBE|HI-?CUBE|9['\"]?6|(?:25|45|L5)\s*[GRHUPBVK][0-6])\b",
            text,
            re.IGNORECASE,
        )
    ):
        return False
    if type_cat == "PRESSURIZED_TANK":
        return bool(
            re.search(r"\b(?:ISO\s+TANK|TANK\s+CONTAINER|20'?TK|22KL)\b", text, re.IGNORECASE)
        )
    if type_cat == "REFRIGERATED":
        return bool(
            re.search(r"\b(?:REEFER|REEF|REFRIGERATED|20'?RF|40'?RF|40'?RH)\b", text, re.IGNORECASE)
        )
    return bool(size_digit)


# Explicit unambiguous caption patterns for within-party `identifierType` verification.
# Checked strictly on the caption prefix preceding a matched identifier value (never matching
# bare unlabeled IDs or generic owner-only prefixes like `IMPORTER` / `EXPORTER`).
_PID_TYPE_CAPTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ECONOMIC_OPERATOR_REGISTRATION_NUMBER", re.compile(r"\bEORI(?:NUMBER)?\b", re.IGNORECASE)),
    (
        "UNIFIED_SOCIAL_CREDIT_CODE",
        re.compile(r"\b(?:USCI|USCC|UNIFIED\s+SOCIAL\s+CREDIT)\b", re.IGNORECASE),
    ),
    (
        "VALUE_ADDED_TAX_NUMBER",
        re.compile(r"\b(?:VAT|TVA|MWST|IVA|UST-?ID)\b", re.IGNORECASE),
    ),
    (
        "TAX_REGISTRATION_NUMBER",
        re.compile(
            r"\b(?:TRN|GSTIN(?:/UIN)?|GST\s*(?:/\s*TAX\s+REG|NO\.?)|TAX\s+REG(?:ISTRATION)?\.?\s*NO)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "COMMERCIAL_REGISTRATION_NUMBER",
        re.compile(
            r"\b(?:CRN|C\.?R\.?\s*NO\.?|COMMERCIAL\s+REG(?:ISTRATION)?|COMPANY\s+REG(?:ISTRATION)?|"
            r"TRADE\s+LICEN[CS]E|TRADE\s+REG(?:ISTRATION)?|ENTERPRISE\s+CODE|"
            r"COC\s+(?:NO|NUMBER)|SIRET|R\.?C\.?S\.?|MERSIS)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "TAX_IDENTIFICATION_NUMBER",
        re.compile(
            r"\b(?:TIN|TAX\s*ID|TAXID|TAXATION\s+NUMBER|TAX\s+NO\.?|TAX\s+NUMBER|"
            r"TAX\s+CODE|CNPJ|CPF|ABN|EIN|VKN|CIF|NIF|RUT|PAN(?:\s+NO\.?)?)\b",
            re.IGNORECASE,
        ),
    ),
    ("NATIONAL_IDENTITY_NUMBER", re.compile(r"\b(?:EMIRATES\s+ID|NATIONAL\s+ID)\b", re.IGNORECASE)),
    ("PASSPORT_NUMBER", re.compile(r"\bPASSPORT\b", re.IGNORECASE)),
    (
        "IMPORTER_EXPORTER_REGISTRATION_NUMBER",
        re.compile(
            r"\b(?:IEC\b|ERN\s+NO|EG\s+EXP\s+REG|EXPORTER\s+REG(?:ISTRATION)?\s+NUM|"
            r"IMPORTER\s+REG(?:ISTRATION)?\s+NUM|IMPORTER\s+REG\.?\s*NO|"
            r"FOREIGN\s+EXPORTER\s+ID|EXPORTER\s+ID|EXP\s+ID|IMPORTER\s+ID|IMP\s+ID)\b",
            re.IGNORECASE,
        ),
    ),
    ("OTHER_PARTY_IDENTIFIER", re.compile(r"\b(?:BIC|SWIFT|LEI|DUNS)\b", re.IGNORECASE)),
)


def _infer_explicit_pid_types(caption_text: str) -> set[str]:
    """Return all explicit unambiguous `identifierType`s signaled by `caption_text`."""
    found: set[str] = set()
    for pid_type, pat in _PID_TYPE_CAPTION_RULES:
        if pat.search(caption_text):
            found.add(pid_type)
    # If an explicit tax/vat/crn/usci caption is present alongside an owner label like
    # `FOREIGN EXPORTER ID`, do not treat the owner label as contradicting the specific type.
    if len(found) > 1 and "IMPORTER_EXPORTER_REGISTRATION_NUMBER" in found:
        found.discard("IMPORTER_EXPORTER_REGISTRATION_NUMBER")
    return found


def _normalize_numeric_candidates(line: str) -> tuple[str, str]:
    """Return `(us_normalized, euro_normalized)` views of `line` without cross-corrupting commas."""
    if "," not in line:
        return line, line
    # US view: strip proper thousands commas (`24,202` -> `24202`, `161,657.00` -> `161657.00`),
    # NEVER stripping 4-digit European decimals like `1234,500`!
    us_view = re.sub(
        r"(?<![0-9.])(\d{1,3}(?:,\d{3})+)(?!\d|,\d)",
        lambda m: m.group(1).replace(",", ""),
        line,
    )
    # European view: `24.202,50` -> `24202.50`, bare `1564,01` -> `1564.01`
    eu_view = re.sub(
        r"\b(\d{1,3}(?:\.\d{3})+),(\d{1,3})\b",
        lambda m: m.group(1).replace(".", "") + "." + m.group(2),
        line,
    )
    eu_view = re.sub(r"(?<=\d),(\d{1,3})(?!\d|\.\d)", r".\1", eu_view)
    return us_view, eu_view


# Exclude `,` as well as `.` on token boundaries so European `1234,01` never matches integer `1234`!
_STRICT_NUM_TOKEN_RE = re.compile(r"(?<![0-9.,])0*(\d+(?:\.\d+)?)(?![0-9.,])")
_NET_WT_CUE_RE = re.compile(
    r"\b(?:NET\s*(?:WEIGHT|WT\.?|WGT\.?)|N\.?\s*W\.?|N/W|NT\.?\s*WT\.?|NET)\b"
    r"(?!\s+(?:TERMS|30|60|90|DAYS))",
    re.IGNORECASE,
)
_GROSS_WT_CUE_RE = re.compile(
    r"\b(?:GROSS\s*(?:WEIGHT|WT\.?|WGT\.?)|G\.?\s*W\.?|GR\.?\s*WT\.?|VGM)\b",
    re.IGNORECASE,
)
_PKG_CONTEXT_RE = re.compile(
    r"\b(?:PACK(?:AGE)?S?|PKGS?|CARTONS?|CTNS?|PALLETS?|PLTS?|DRUMS?|BAGS?|BOX(?:ES)?|"
    r"CASES?|CRATES?|BALES?|BUNDLES?|BDLS?|ROLLS?|COILS?|SACKS?|TOTES?|IBCS?|PAILS?|"
    r"BUCKETS?|KEGS?|CASKS?|BARRELS?|TRAYS?|BINS?|REELS?|SPOOLS?|SKIDS?|RACKS?|FRAMES?|"
    r"PIECES?|PCS|UNITS?|TANKS?|CYLINDERS?|CANS?|TINS?|JARS?|BOTTLES?|POUCHES?|SLEEVES?|"
    r"TUBES?|SHEETS?|PLATES?|BARS?|PIPES?|BEAMS?|LOGS?|BLOCKS?|SLABS?|INGOTS?|VEHICLES?|"
    r"AUTOS?|CARS?|TRUCKS?|MACHINES?|SETS?|LOTS?|PARCELS?|ENVELOPES?|BULK|CONTAINERS?|"
    r"CTRS?|LOOSE|UNPACK(?:ED|AGED)|PLASTIC|WOOD(?:EN)?|STEEL|METAL|FIB(?:ER|RE)|RIGID|"
    r"FLEXIBLE|CORRUGATED|WOVEN|PAPER|SHRINK|SKIDDED|CRATED|PALLETIZED|TOTAL|STC|"
    r"SAID\s+TO\s+CONTAIN|NO\.?\s*OF\s*PKGS?)\b",
    re.IGNORECASE,
)
_SHIPPER_CAPTION_RE = re.compile(
    r"^(?:\d{1,2}\.\s*)?(?:SHIPPER(?:\s*/\s*EXPORTER)?|EXPORTER(?:\s*/\s*SHIPPER)?)"
    r"(?:\s*\([^)]+\))?\s*:?$",
    re.IGNORECASE,
)
_CONSIGNEE_CAPTION_RE = re.compile(
    r"^(?:\d{1,2}\.\s*)?CONSIGNEE(?:\s*\([^)]+\))?\s*:?$",
    re.IGNORECASE,
)
_NOTIFY_CAPTION_RE = re.compile(
    r"^(?:\d{1,2}\.\s*)?(?:1ST\s+|FIRST\s+|ALSO\s+)?NOTIFY(?:\s+PARTY|\s+ADDRESS)?"
    r"(?:\s*\([^)]+\))?\s*:?$",
    re.IGNORECASE,
)
_POL_CAPTION_RE = re.compile(
    r"\b(?:PORT\s+(?:OF\s+)?LOADING|LOAD(?:ING)?\s+PORT)\b",
    re.IGNORECASE,
)
_POD_CAPTION_RE = re.compile(
    r"\b(?:PORT\s+(?:OF\s+)?DISCHARGE|DISCHARGE\s+PORT)\b",
    re.IGNORECASE,
)
_GENERIC_PID_HEADER_RE = re.compile(
    r"\b(?:REGISTRATION\s+NUMBER|IDENTIFICATION\s+NUMBER|EXPORTER\s+ID|IMPORTER\s+ID|"
    r"FOREIGN\s+EXPORTER\s+ID|LOCAL\s+IMPORTER\s+ID|EXPORTER\s+REG(?:ISTRATION)?\.?\s*NO\.?|"
    r"IMPORTER\s+REG(?:ISTRATION)?\.?\s*NO\.?|SHIPPER\s+ID|REG\.?\s*NO\.?|ID\s*NO\.?)\b",
    re.IGNORECASE,
)
_BOOKING_CUE_RE = re.compile(
    r"(?:BOOKING(?:\s*(?:NO|NUM|NUMBER|REF|#)\.?)?|"
    r"\b(?:BKG|BOOK\.?\s*NO|BK\.?\s*NO|BKG\.?\s*NO|B\s*/\s*N)\b)",
    re.IGNORECASE,
)
_FWD_CAPTION_RE = re.compile(
    r"^(?:\d{1,2}\.\s*)?(?:FORWARDING\s+AGENT|EXPORT\s+AGENT|SHIPPER'?S\s+FORWARDING)"
    r"(?:\s*[-/]\s*[A-Z.\s]{1,25})?\s*:?$",
    re.IGNORECASE,
)
_DELIV_AGENT_CAPTION_RE = re.compile(
    r"^(?:\d{1,2}\.\s*)?(?:DELIVERY\s+AGENT|DESTINATION\s+AGENT|FOR\s+DELIVERY|"
    r"PLEASE\s+APPLY|AGENT\s+AT\s+PORT\s+OF\s+DISCHARGE|CARGO\s+RELEASE\s+AGENT|"
    r"LOCAL\s+DELIVERY\s+AGENT|DISCHARGE\s+PORT\s+AGENT|FOR\s+RELEASE\s+OF\s+CARGO)",
    re.IGNORECASE,
)
_INVOICE_LINE_RE = re.compile(r"\b(?:INVOICE|INV\.?\s*(?:NO|DATE|DT|REF))\b", re.IGNORECASE)
_SOB_CUE_RE = re.compile(
    r"\b(?:SHIPPED\s+ON\s+BOARD|LADEN\s+ON\s+BOARD|ON\s+BOARD|S\.?O\.?B\.?)\b",
    re.IGNORECASE,
)
_ISSUE_DATE_CUE_RE = re.compile(
    r"\b(?:DATE\s+OF\s+ISSUE|PLACE\s*(?:AND|&)\s*DATE\s+OF\s+ISSUE|ISSUED\s+(?:AT|ON|DATE)|"
    r"SIGNED|DATED)\b",
    re.IGNORECASE,
)
_SUMMARY_TOTAL_LINE_RE = re.compile(
    r"\b(?:GRAND\s+TOTAL|TOTAL\s*\(|TOTAL\s+PACKAGES|SAY\s+TOTAL|SAID\s+TO\s+CONTAIN|"
    r"TOTAL\s+GROSS|TOTAL\s+WEIGHT|TOTAL\s+CONTAINERS)\b",
    re.IGNORECASE,
)
_WRAPPED_SEAL_CAP = re.compile(
    r"\b(?:SEAL(?:[ \t]*(?:NUMBER|NUM|NO|#)\.?)?|S/L|SL)[ \t]*[:#-]$", re.I
)
_EXPLICIT_SEAL_SCAN_RE = re.compile(
    r"\b(?:SEAL(?:[ \t]*(?:NUMBER|NUM|NO|#)\.?)?|S/L|SL)(?:[ \t]*[:#-][ \t]*|[ \t]+)"
    r"(?:(?:SHIPPER|CARRIER|CUSTOMS|TERMINAL|AGENT)[ \t]+)?"
    r"([A-Z0-9][A-Z0-9-]{4,14})\b(?![.,]\d)",
    re.I,
)
_EXPORTER_COUNTRY_CODE = re.compile(
    r"^(?:FOREIGN +)?EXPORTER +COUNTRY +CODE *[:#-]? *([A-Z]{2})\b", re.M
)
_EXPLICIT_PID_VALUE_SCAN_RE = re.compile(
    r"\b(?:VAT|EORI|USCI|USCC|TRN|TIN|CRN|GSTIN|IEC|ERN|DUNS|UNIFIED SOCIAL CREDIT CODE|"
    r"CNPJ(?:/CPF)?|PASSPORT|COMMERCIAL REG(?:ISTRATION)?|TAX(?:ATION)?(?:\s*ID)?|"
    r"(?:EXP(?:ORTER)?|IMP(?:ORTER)?|SHIPPER|CONSIGNEE)\s+(?:ID|REGISTRATION|NUMBER)|EG EXP REG)"
    r"(?:\s+(?:REG(?:ISTRATION)?\.?\s*)?(?:(?:NUMBER|NO|ID|CODE)\b)?)?"
    r"\s*\.?\s*[:#-]?\s*([A-Z0-9][A-Z0-9.\-/]{4,}[A-Z0-9])\b",
    re.I,
)
_MONTH_NUM_TO_ABBR: dict[int, tuple[str, str]] = {
    1: ("JAN", "JANUARY"),
    2: ("FEB", "FEBRUARY"),
    3: ("MAR", "MARCH"),
    4: ("APR", "APRIL"),
    5: ("MAY", "MAY"),
    6: ("JUN", "JUNE"),
    7: ("JUL", "JULY"),
    8: ("AUG", "AUGUST"),
    9: ("SEP", "SEPTEMBER"),
    10: ("OCT", "OCTOBER"),
    11: ("NOV", "NOVEMBER"),
    12: ("DEC", "DECEMBER"),
}
_PKG_FAMILY_WITNESS_RE: dict[str, re.Pattern[str]] = {
    "PACKAGE": re.compile(r"\b(?:PACK(?:AGE)?S?|PKGS?|COLLI(?:ES)?)\b", re.I),
    "BAG": re.compile(r"\b(?:BAGS?|SACKS?|BG|BGS)\b", re.I),
    "BALE": re.compile(r"\b(?:BALES?|BLS?)\b", re.I),
    "BARREL": re.compile(r"\b(?:BARRELS?|BBLS?)\b", re.I),
    "BIN": re.compile(r"\b(?:BINS?)\b", re.I),
    "BLOCK": re.compile(r"\b(?:BLOCKS?)\b", re.I),
    "BOTTLE": re.compile(r"\b(?:BOTTLES?|BTLS?)\b", re.I),
    "BOX": re.compile(r"\b(?:BOX(?:ES)?|BXS?)\b", re.I),
    "BUCKET": re.compile(r"\b(?:BUCKETS?|PAILS?)\b", re.I),
    "BULK": re.compile(r"\b(?:BULK)\b", re.I),
    "BUNDLE": re.compile(r"\b(?:BUNDLES?|BDLS?|BNDS?)\b", re.I),
    "CAN": re.compile(r"\b(?:CANS?|TINS?)\b", re.I),
    "CARTON": re.compile(r"\b(?:CARTONS?|CTNS?|CARTOONS?)\b", re.I),
    "CASE": re.compile(r"\b(?:CASES?|CS)\b", re.I),
    "CASK": re.compile(r"\b(?:CASKS?|CKS?)\b", re.I),
    "COIL": re.compile(r"\b(?:COILS?)\b", re.I),
    "CRATE": re.compile(r"\b(?:CRATES?|CRTS?)\b", re.I),
    "CYLINDER": re.compile(r"\b(?:CYLINDERS?|CYLS?)\b", re.I),
    "DRUM": re.compile(r"\b(?:DRUMS?|DMS?|DRS?)\b", re.I),
    "FLEXIBAG": re.compile(r"\b(?:FLEXI\s*BAGS?|FLEXITANK)\b", re.I),
    "FLEXITANK": re.compile(r"\b(?:FLEXI\s*TANKS?|FLEXIBAG)\b", re.I),
    "INGOT": re.compile(r"\b(?:INGOTS?)\b", re.I),
    "INTERMEDIATE_BULK_CONTAINER": re.compile(
        r"\b(?:IBCS?|IBC\s+TOTES?|INTERMEDIATE\s+BULK|TOTES?)\b", re.I
    ),
    "JERRICAN": re.compile(r"\b(?:JERRICANS?|JERRY\s*CANS?)\b", re.I),
    "LOT": re.compile(r"\b(?:LOTS?)\b", re.I),
    "OCTABIN": re.compile(r"\b(?:OCTABINS?)\b", re.I),
    "PALLET": re.compile(r"\b(?:PALLETS?|PLTS?|PALS?|PALLETIZED)\b", re.I),
    "PARCEL": re.compile(r"\b(?:PARCELS?)\b", re.I),
    "PIECE": re.compile(r"\b(?:PIECES?|PCS?|PC)\b", re.I),
    "RACK": re.compile(r"\b(?:RACKS?)\b", re.I),
    "REEL": re.compile(r"\b(?:REELS?|SPOOLS?)\b", re.I),
    "ROLL": re.compile(r"\b(?:ROLLS?|RLS?)\b", re.I),
    "SACK": re.compile(r"\b(?:SACKS?|BAGS?)\b", re.I),
    "SET": re.compile(r"\b(?:SETS?)\b", re.I),
    "SHEET": re.compile(r"\b(?:SHEETS?)\b", re.I),
    "SKID": re.compile(r"\b(?:SKIDS?|SKIDDED)\b", re.I),
    "SLAB": re.compile(r"\b(?:SLABS?)\b", re.I),
    "TANK": re.compile(r"\b(?:TANKS?)\b", re.I),
    "TRAY": re.compile(r"\b(?:TRAYS?)\b", re.I),
    "TUBE": re.compile(r"\b(?:TUBES?)\b", re.I),
    "UNIT": re.compile(r"\b(?:UNITS?|UNT)\b", re.I),
    "UNPACKAGED": re.compile(r"\b(?:UNPACK(?:AGED|ED)|LOOSE|BARE)\b", re.I),
    "VEHICLE": re.compile(r"\b(?:VEHICLES?|UNITS?|CARS?|TRUCKS?|AUTOS?)\b", re.I),
}
_PKG_MATERIAL_WITNESS_RE: dict[str, re.Pattern[str]] = {
    "WOOD": re.compile(r"\b(?:WOOD(?:EN)?|TIMBER)\b", re.I),
    "PLASTIC": re.compile(r"\b(?:PLASTIC|HDPE|LDPE|POLY(?:PROPYLENE|ETHYLENE)?|PP)\b", re.I),
    "STEEL": re.compile(r"\b(?:STEEL)\b", re.I),
    "METAL": re.compile(r"\b(?:METAL(?:LIC)?|IRON|STEEL|TIN)\b", re.I),
    "ALUMINIUM": re.compile(r"\b(?:ALUMIN(?:IUM|UM)|ALU)\b", re.I),
    "PAPER": re.compile(r"\b(?:PAPER|KRAFT)\b", re.I),
    "CARDBOARD": re.compile(r"\b(?:CARDBOARD|CORRUGATED)\b", re.I),
    "FIBREBOARD": re.compile(r"\b(?:FIB(?:RE|ER)\s*BOARD|CORRUGATED)\b", re.I),
    "FIBRE": re.compile(r"\b(?:FIB(?:RE|ER))\b", re.I),
    "TEXTILE": re.compile(r"\b(?:TEXTILE|JUTE|WOVEN|CLOTH|FABRIC)\b", re.I),
    "PLYWOOD": re.compile(r"\b(?:PLYWOOD|PLY)\b", re.I),
    "GLASS": re.compile(r"\b(?:GLASS)\b", re.I),
}
_MATERIAL_PHRASE = re.compile(
    r"\b(?:STEEL|WOODEN|WOOD|PLASTIC|PLYWOOD|CORRUGATED|FIBRE|FIBER|ALUMINIUM|ALUMINUM|"
    r"CARDBOARD|FIBREBOARD|FIBERBOARD|PAPER|GLASS|METAL)[ \t]+"
    r"(?P<family>DRUMS?|CRATES?|BOXES?|BAGS?|CARTONS?|PALLETS?|CASES?|CASKS?|"
    r"BARRELS?|PAILS?|JERRICANS?|BOTTLES?|CANS?|SACKS?|BUCKETS?|IBCS?)\b",
    re.I,
)
_PACKED_IN = re.compile(
    r"\b(?:IN|INTO|PACKED|PACKAGED)\s+(?:[\d,.]+\s*(?:L(?:ITRES?|ITERS?)?|ML|KG|GAL)?\s*)?$"
)
_COUNTRY_ALIAS_PATTERNS: dict[str, tuple[str, ...]] = {
    "UNITED STATES": ("UNITED STATES", "USA", "U.S.A", "U.S.", "US"),
    "UNITED KINGDOM": ("UNITED KINGDOM", "UK", "U.K.", "GREAT BRITAIN", "ENGLAND"),
    "UNITED ARAB EMIRATES": (
        "UNITED ARAB EMIRATES",
        "UAE",
        "U.A.E.",
        "DUBAI",
        "ABU DHABI",
        "SHARJAH",
    ),
    "CHINA": ("CHINA", "P.R.C.", "PRC", "P.R. CHINA"),
    "TURKEY": ("TURKEY", "TURKIYE"),
    "SOUTH KOREA": ("SOUTH KOREA", "KOREA", "REPUBLIC OF KOREA"),
    "NEW ZEALAND": ("NEW ZEALAND", "N.Z.", "NZ"),
    "NETHERLANDS": ("NETHERLANDS", "HOLLAND", "NL"),
    "GERMANY": ("GERMANY", "DEUTSCHLAND"),
    "EGYPT": ("EGYPT", "EGIPTO", "A.R.E."),
    "SAUDI ARABIA": ("SAUDI ARABIA", "KSA", "K.S.A."),
    "TAIWAN": ("TAIWAN", "R.O.C."),
    "SOUTH AFRICA": ("SOUTH AFRICA", "R.S.A."),
    "ITALY": ("ITALY", "ITALIA"),
    "SPAIN": ("SPAIN", "ESPANA"),
    "BRAZIL": ("BRAZIL", "BRASIL"),
    "INDIA": ("INDIA",),
    "SINGAPORE": ("SINGAPORE",),
    "VIETNAM": ("VIETNAM", "VIET NAM"),
}


def _date_surface_regex(iso_str: str) -> re.Pattern[str] | None:
    """Build a regex matching any authentic maritime date surface for ISO `YYYY-MM-DD`."""
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", iso_str.strip())
    if not m:
        return None
    yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if mo not in _MONTH_NUM_TO_ABBR:
        return None
    m_abbr, m_full = _MONTH_NUM_TO_ABBR[mo]
    yy = f"{yr % 100:02d}"
    d_pat = rf"0?{dy}"
    m_pat = rf"0?{mo}"
    m_txt = rf"(?:{m_abbr}\.?|{m_full})"
    pat = (
        rf"(?<!\d)(?:"
        rf"{yr}[\-/\.\s]{m_pat}[\-/\.\s]{d_pat}|"
        rf"{d_pat}[\-/\.\s]{m_pat}[\-/\.\s](?:{yr}|{yy})|"
        rf"{m_pat}[\-/\.\s]{d_pat}[\-/\.\s](?:{yr}|{yy})|"
        rf"{d_pat}[\-\s,/\.]+{m_txt}[\-\s,/\.]+(?:{yr}|{yy})|"
        rf"{m_txt}[\-\s,/\.]+{d_pat}(?:ST|ND|RD|TH)?[\-\s,/\.]+(?:{yr}|{yy})"
        rf")(?!\d)"
    )
    return re.compile(pat, re.IGNORECASE)


def _token_bounded_id_pattern(raw_id: str) -> re.Pattern[str] | None:
    """Token-bounded separator-tolerant pattern so short IDs cannot match interior substrings."""
    norm = _norm_alnum(raw_id)
    if len(norm) < 4:
        return None
    parts = [re.escape(ch) for ch in norm]
    return re.compile(r"(?<![A-Z0-9])" + r"[\s\-/\.]*".join(parts) + r"(?![A-Z0-9])", re.IGNORECASE)


_BL_NO_CAPTION_RE = re.compile(
    r"\b(?:B/L\s*(?:NO|NUM|NUMBER|#)\.?|BILL\s+OF\s+LADING\s*(?:NO|NUM|NUMBER|#)\.?|"
    r"WAYBILL\s*(?:NO|NUM|NUMBER|#)\.?|DOCUMENT\s*(?:NO|NUM|NUMBER|#)\.?|"
    r"M?BL\s*(?:NO|NUMBER)\.?|M?B/L\s*#|B/L\s*REF\.?)\b",
    re.IGNORECASE,
)
_SCAC_CUE_RE = re.compile(
    r"\bSCAC(?:\s*CODE)?\b",
    re.IGNORECASE,
)
_ACID_INLINE_RE = re.compile(
    r"ACID(?:\s*(?:NO|NUM|NUMBER|#)\.?)?\s*[:\-]?\s*\d{19}\b",
    re.IGNORECASE,
)
_ACID_LABEL_RE = re.compile(r"\bACID(?:\s*(?:NO|NUM|NUMBER|#)\.?)?\b", re.IGNORECASE)
_ACID_19D_RE = re.compile(r"(?<!\d)\d{19}(?!\d)")


def _strip_acid_numbers(lines: Sequence[str]) -> list[str]:
    """Remove 19-digit Egypt ACID numbers so they never falsely witness a party ID substring."""
    cleaned: list[str] = []
    for li, ln in enumerate(lines):
        out = _ACID_INLINE_RE.sub(" ", ln)
        if _ACID_LABEL_RE.search(ln) or (li > 0 and _ACID_LABEL_RE.search(lines[li - 1])):
            out = _ACID_19D_RE.sub(" ", out)
        cleaned.append(out)
    return cleaned


def _flexible_id_pattern(raw_id: str) -> re.Pattern[str] | None:
    """Build a separator-tolerant regex for an alphanumeric ID (e.g. `MAEU1234` vs `MAEU 1234`)."""
    norm = _norm_alnum(raw_id)
    if len(norm) < 4:
        return None
    parts = [re.escape(ch) for ch in norm]
    return re.compile(r"[\s\-/\.]*".join(parts), re.IGNORECASE)


def _line_has_exact_measure(line: str, target_num: float) -> bool:
    """Return True iff `line` contains a decimal-bounded numeric token matching `target_num`."""
    us_clean, eu_clean = _normalize_numeric_candidates(line)
    for view in (us_clean,) if us_clean == eu_clean else (us_clean, eu_clean):
        for m in _STRICT_NUM_TOKEN_RE.finditer(view):
            raw_tok = m.group(1)
            try:
                parsed = float(raw_tok)
            except ValueError:
                continue
            if "." in raw_tok:
                dec_len = len(raw_tok.split(".", 1)[1])
                tol = 0.00051 if dec_len >= 3 else 0.0051
            else:
                # Reject rounded integer prefixes when target has a meaningful fractional part,
                # and reject off-by-one integer mutations!
                tol = 0.0051
            if abs(parsed - target_num) <= tol:
                return True
    return False


def _measure_value_witnessed(
    val: Any,
    unit: str,
    non_legal_lines: Sequence[str],
    header_unit_witnessed: bool,
    *,
    require_inline_unit: bool,
    non_legal_items: Sequence[tuple[str, tuple[float, float, float, float]]] = (),
) -> bool:
    """Verify measure `val` + `unit` is witnessed either inline or via confirmed column header."""
    unit_re = _UNIT_REGEX.get(unit.lower())
    if unit_re is None:
        return True
    try:
        num = float(val)
    except (TypeError, ValueError):
        return True

    any_val_found = False
    inline_unit_found = False
    for idx, line in enumerate(non_legal_lines):
        if not _line_has_exact_measure(line, num):
            continue
        any_val_found = True
        if unit_re.search(line):
            inline_unit_found = True
            break
        # Allow unit on immediately adjacent OCR line (PP-OCRv6 splitting value & unit)
        if idx + 1 < len(non_legal_lines) and unit_re.search(non_legal_lines[idx + 1]):
            inline_unit_found = True
            break
        # Allow unit directly below the wrapped number in the same narrow table column
        # (even if another column's OCR line sits between them in top-to-bottom sort order!)
        if idx < len(non_legal_items):
            vx1, _vy1, vx2, vy2 = non_legal_items[idx][1]
            for u_txt, (ux1, uy1, ux2, _uy2) in non_legal_items:
                if (
                    unit_re.fullmatch(u_txt.strip())
                    and (uy1 >= vy2 - 0.004)
                    and (uy1 <= vy2 + 0.025)
                    and (min(vx2, ux2) - max(vx1, ux1) > 0.005)
                ):
                    inline_unit_found = True
                    break
            if inline_unit_found:
                break
    # Strict numeric fidelity: NEVER return True when the exact numeric value is missing from OCR!
    return inline_unit_found or (
        not require_inline_unit and header_unit_witnessed and any_val_found
    )


# Keep the entire declaration local. A ratio denotes the *denominator*. A
# second spelling in parentheses is corroboration and must agree with it.
_ORIG_ATOM = r"(?:ZERO|ONE|TWO|THREE|FOUR|FIVE|0?[0-5])"
_ORIG_DECL = (
    rf"(?P<count>{_ORIG_ATOM})"
    rf"(?:\s*(?:/|OF)\s*(?P<total>{_ORIG_ATOM})|\s*\(\s*(?P<word>{_ORIG_ATOM})\s*\))?"
    r"(?![A-Z0-9]|\s*[/\uff08(])"
)
_ORIG_INLINE = re.compile(
    r"^\s*(?:\.?\s*(?:BILLS?(?:\(S\))?(?:\s+OF\s+LADING)?|B(?:\(S\))?(?:/LS?)?))?"
    r"\s*(?:ISSUED)?[\s:.#-]*" + _ORIG_DECL,
    re.I,
)
_ORIG_CELL = re.compile(
    r"(?:OF\s+(?=[A-Z]))?" + _ORIG_DECL + r"(?:\s+ORIGINALS?(?:\s*/\s*\d+\s+COP(?:Y|IES))?)?", re.I
)
_PAGE_CAPTION = re.compile(r"PAGE(?:\s+NO\.?)?", re.I)


def _declared_counts(match: re.Match[str]) -> set[int]:
    tokens = (match["total"] or match["count"], match["word"])
    return {int(t) if t.isdigit() else _WORD_TO_NUM[t.upper()] for t in tokens if t is not None}


def _count_surface(text: str) -> str:
    """Normalize paired ZERO spellings only, never infer a denominator in 0/O."""
    if "ZERO" not in text.upper():
        return text
    text = text.replace("\uff08", "(").replace("\uff09", ")")
    text = re.sub(r"\bZERO\s*\(\s*O\s*\)", "ZERO (0)", text, flags=re.I)
    return re.sub(r"\bO\s*\(\s*ZERO\s*\)", "0 (ZERO)", text, flags=re.I)


def _check_originals_witness(
    n_orig: int | None,
    cover_items: Sequence[tuple[str, tuple[float, float, float, float]]],
    non_legal_lines: Sequence[str],
    *,
    riders: Sequence[Sequence[_Item]] = (),
) -> str | None:
    """Check all explicit declarations, independent of order and optional target value."""
    declared: set[int] = set()
    for line in non_legal_lines:
        line = _count_surface(line)
        if bracket := _ORIG_BRACKET_RE.fullmatch(line):
            declared.add(int(bracket[1]))
        elif "ORIG" in line.upper() or "NEGOTIABLE" in line.upper():
            for cap in _ORIG_CAPTION_RE.finditer(line):
                if inline := _ORIG_INLINE.match(line[cap.end() :]):
                    declared.update(_declared_counts(inline))

    # Caption and value often occupy different OCR regions. Only a count-shaped
    # cell qualifies. Page fractions and text inside adjacent fields are not counts.
    cells = []
    for text, box in cover_items:
        text = _count_surface(text)
        if m := _ORIG_CELL.fullmatch(text):
            cells.append((m, box))
    if cells:
        page_caps = [bx for t, bx in cover_items if _PAGE_CAPTION.fullmatch(t)]
        for text, (x, y, right, bottom) in cover_items:
            if "ORIG" not in text.upper() and "NEGOTIABLE" not in text.upper():
                continue
            cap = _ORIG_CAPTION_RE.search(text)
            if (
                not cap
                or _LEGAL_BOILERPLATE_RE.search(text)
                or _ORIG_INLINE.match(text[cap.end() :])
            ):
                continue
            nearby = []
            for m, (left, top, rx, _by) in cells:
                if any(
                    left >= px - 0.015
                    and (rx + left) / 2 <= pr + 0.02
                    and pb - 0.006 <= top <= pb + 0.05
                    for px, _, pr, pb in page_caps
                ):
                    continue
                # Preserve the permitted cover slot envelope. Select the nearest
                # value along the row or column instead of searching until one fits.
                if (
                    x - 0.015 <= left
                    and (rx + left) / 2 <= right + 0.04
                    and bottom - 0.006 <= top <= bottom + 0.085
                ):
                    nearby.append((abs(left - x) + max(0, top - bottom), m))
                elif right - 0.008 <= left <= right + 0.10 and abs(top - y) <= 0.015:
                    nearby.append((abs(top - y) + max(0, left - right), m))
            if nearby:
                best = min(d for d, _ in nearby)
                for distance, match in nearby:
                    if distance == best:
                        declared.update(_declared_counts(match))

    # An overflow declaration can put the caption and its signed value
    # on different lines of the same rider. Do not mix page coordinates,
    # or let an earlier cover declaration suppress a contradictory rider.
    for rider in riders:
        for text, box in rider:
            if "ORIG" not in text.upper() and "NEGOTIABLE" not in text.upper():
                continue
            caption = _ORIG_CAPTION_RE.search(text)
            if not caption or text[caption.end() :].strip(" :.-"):
                continue
            line = _next_wrapped_line(box, rider)
            if match := _ORIG_CELL.fullmatch(_count_surface(line)):
                declared.update(_declared_counts(match))

    # Detached double spellings and word denominators are strong evidence. A bare numeric fraction
    # without any caption could instead be a page number.
    if not declared:
        for line in non_legal_lines:
            m = _ORIG_CELL.fullmatch(line)
            if m and (m["word"] or (m["total"] and m["total"].isalpha())):
                declared.update(_declared_counts(m))
    if n_orig is None:
        return "numberOfOriginals_omitted" if declared else None
    if not declared:
        return f"numberOfOriginals_unwitnessed:expected={n_orig}"
    if declared != {n_orig}:
        return f"numberOfOriginals_contradiction:expected={n_orig}:found={sorted(declared)}"
    return None


_Box = tuple[float, float, float, float]
_Item = tuple[str, _Box]


def _next_wrapped_item(box: _Box, items: Sequence[_Item]) -> _Item | None:
    """Nearest physical continuation even if another column intervenes in Paddle order.

    Probe criteria are in line heights, independent of the page resolution. Do not
    jump over a line or search for a convenient match in the other column.
    """
    x, y, _, bottom = box
    if bottom <= y:
        return None
    lowest = float("inf")
    candidate = None
    for item in items:
        left, top, _, end = item[1]
        if not bottom - (bottom - y) * 0.25 <= top <= lowest:
            continue
        h = max(end - top, bottom - y)
        if top - bottom <= h and abs(left - x) <= 0.5 * h:
            candidate = item if top < lowest else None
            lowest = top
    return candidate


def _next_wrapped_line(box: _Box, items: Sequence[_Item]) -> str:
    matched = _next_wrapped_item(box, items)
    return matched[0] if matched is not None else ""


_CONTACT_INSERTION = re.compile(
    r"^(?:TEL(?:EPHONE)?|FAX|PHONE|MOB(?:ILE)?)\s*[:.]?\s*[+(0-9]", re.I
)


def _paired_port_columns(
    pol_caps: Sequence[_Item],
    pod_caps: Sequence[_Item],
    items: Sequence[_Item],
    pol: str,
    pod: str,
) -> tuple[str, str] | None:
    """Resolve both columns as a pair when captions are centered and entries start at left.

    Headings must stand alone. For neighboring columns, use half the pitch
    on either side of the heading center. Stacked rows can also be resolved
    by direct horizontal overlap. The labels identify the unordered set of ports, never their slots.
    """
    if len(pol_caps) != 1 or len(pod_caps) != 1:
        return None
    (loading, a), (discharge, b) = pol_caps[0], pod_caps[0]
    if not _POL_CAPTION_RE.fullmatch(loading.strip(" :.*")) or not _POD_CAPTION_RE.fullmatch(
        discharge.strip(" :.*")
    ):
        return None
    stacked = a[3] < b[1] or b[3] < a[1]
    if not stacked and not (a[2] < b[0] or b[2] < a[0]):
        return None

    mid_a, mid_b = (a[0] + a[2]) / 2, (b[0] + b[2]) / 2
    radius = abs(mid_b - mid_a) / 2
    ports = {pol, pod}
    pair: list[str] = []
    for cap, mid in ((a, mid_a), (b, mid_b)):
        _, top, right, bottom = cap
        values = []
        for text, (x1, y1, x2, y2) in items:
            if y2 <= top or y1 > bottom + (bottom - top):
                continue
            center_y = (y1 + y2) / 2
            # A genuine inline entry competing with the row below defeats
            # the paired interpretation. Mere OCR box-edge overlap does not.
            name = _norm_alnum(text.replace("\N{FULLWIDTH COMMA}", ",").partition(",")[0])
            if name not in ports:
                continue
            if top <= center_y <= bottom and right <= x1:
                return None
            if center_y <= bottom or y1 <= top:
                continue
            in_column = abs((x1 + x2) / 2 - mid) < radius
            if not (in_column or (stacked and max(x1, cap[0]) < min(x2, right))):
                continue
            values.append(name)
        if len(values) != 1:
            return None
        pair.append(values[0])
    if set(pair) != ports:
        return None
    return pair[0], pair[1]


def _wrapped_witness(
    norm: str,
    items: Sequence[_Item],
    normalized: Sequence[str],
    *,
    party_ids: set[str] | None = None,
) -> bool:
    # Most witnesses need no geometric search. Keep a region boundary in
    # the fast path so text from adjacent columns cannot jointly qualify.
    if norm in "\n".join(normalized):
        return True
    for (_, box), first in zip(items, normalized, strict=True):
        if not first or first[-1] not in norm:
            continue
        # Paddle also splits one printed line into touching sibling boxes.
        _, top, right, bottom = box
        height = bottom - top
        if height > 0:
            for other, (left, y, _, end) in items:
                if (
                    abs(left - right) <= height
                    and abs(y - top) <= height / 2
                    and end > top
                    and norm in first + _norm_alnum(other)
                ):
                    return True
        following = _next_wrapped_item(box, items)
        if following and norm in first + _norm_alnum(following[0]):
            return True
        # Clerk interleaves phone or owner-ID lines inside some delivery addresses.
        # Only step over this explicit interruption, under the same geometry.
        if (
            party_ids is not None
            and following
            and (
                _CONTACT_INSERTION.match(following[0])
                or any(
                    _norm_alnum(following[0]).endswith(pid) for pid in party_ids if len(pid) >= 6
                )
            )
        ):
            following = _next_wrapped_item(following[1], items)
            if following and norm in first + _norm_alnum(following[0]):
                return True
    return False


_VESSEL_CAP = re.compile(
    r"^(?:\d+\.\s*)?(?:(?:OCEAN|INTENDED|CARRYING)\s+)?VESSEL(?:\s+NAME)?"
    r"(?:\s*(?:AND|[&/-])?\s*VOY(?:AGE)?\.?\s*(?:NO\.?|NUMBER)?)?\s*:?$",
    re.I,
)
_NON_VESSEL = re.compile(
    r"^(?:PORT|PLACE|DISCHARGE|LOADING|VOY(?:AGE)?|ROUTING|CARRIER|DATE|"
    r"SEE ATTACHED|FREIGHT|SHIPPED|MARKS|VESSEL|IMO|RECEIPT|CONTAINER|DELIVERY|PRE[- ]CARRIAGE)\b",
    re.I,
)
_NAMED_VESSEL = re.compile(r"^(?:OCEAN\s+)?VESSEL(?:\s+NAME)?\s*:\s*[A-Z]", re.I)


def _attached_vessel(vessel: str, voyage: str, bill: str, pages: Sequence[Sequence[_Item]]) -> bool:
    """Require a face cross-reference, the same bill and a local rider declaration."""
    if len(pages) < 2 or not bill:
        return False
    if not any(
        _VESSEL_CAP.fullmatch(text) and _next_wrapped_line(box, pages[0]).upper() == "SEE ATTACHED"
        for text, box in pages[0]
    ):
        return False
    reference = _token_bounded_id_pattern(bill)
    if reference is None:
        return False
    for rider in pages[1:]:
        if not any(reference.search(t) for t, _ in rider):
            continue
        for text, box in rider:
            if _VESSEL_CAP.fullmatch(text):
                value = _next_wrapped_line(box, rider)
                name, _, suffix = value.partition("/")
                # Strip an MV prefix before separating the slash-delimited voyage.
                if name.strip().upper() == "M" and suffix.upper().startswith("V "):
                    name, _, suffix = suffix[2:].partition("/")
                if _norm_alnum(name) in (vessel, "mv" + vessel) and (
                    not voyage or _norm_alnum(suffix) in (voyage, "v" + voyage)
                ):
                    return True
    return False


def _has_entered_vessel(items: Sequence[_Item], transport: Mapping[str, Any]) -> bool:
    """Blank vessel slots and voyage-only cells are legal. Require a local name."""
    voyage = _norm_alnum(str(transport.get("voyageNumber") or ""))
    for text, box in items:
        if "VESSEL" not in text.upper():
            continue
        if _NAMED_VESSEL.match(text):
            return True
        if not _VESSEL_CAP.fullmatch(text):
            continue
        candidate = _next_wrapped_line(box, items)
        if (
            candidate
            and not _NON_VESSEL.search(candidate)
            and _norm_alnum(candidate) != voyage
            and re.search(r"[A-Z]{3}", candidate, re.I)
        ):
            return True
    return False


_COUNTRY_CODES = {country: code for code, country in TRADING_COUNTRY_NAMES.items()}


def _local_country(
    country: str,
    party: Mapping[str, Any],
    slot: str,
    items: Sequence[_Item],
    normalized: Sequence[str],
) -> bool:
    """Require both an owner anchor and physical support for a country.

    A route or another party can contain the desired destination by coincidence.
    Two-letter country codes are permitted only as terminal address tokens.
    """
    addr = str(party.get("addressLine") or "").upper()
    party_ids = {
        _norm_alnum(str(pid.get("value") or "")) for pid in party.get("partyIdentifiers") or ()
    }
    aliases = _COUNTRY_ALIAS_PATTERNS.get(country, (country,))
    code = _COUNTRY_CODES.get(country)
    for alias in aliases:
        if alias not in addr:
            continue
        match = re.search(rf"(?<![A-Z]){re.escape(alias)}(?![A-Z])", addr)
        if match:
            # Bind to the preceding address token when the slot itself
            # doesn't establish ownership (e.g. addresses on a rider).
            prefix = addr[: match.start()].rstrip(" ,.-(").split()
            anchor = _norm_alnum(alias)
            if anchor not in slot and prefix:
                anchor = _norm_alnum(prefix[-1]) + anchor
            if _wrapped_witness(anchor, items, normalized, party_ids=party_ids):
                return True
    # A separate PO-box suffix can follow a terminal ISO code.
    if "BOX" in addr:
        addr = re.sub(r"\s*\(P\.?\s*O\.?\s*BOX\s*\d+\)\s*$", "", addr)
    if code and re.search(rf"(?<![A-Z]){code}[.\s,)]*$", addr):
        # A two-letter code alone can be an unrelated word elsewhere on the page.
        tail = " ".join(addr.split()[-2:])
        if _wrapped_witness(_norm_alnum(tail), items, normalized, party_ids=party_ids):
            return True
    if not addr:
        return any(len(alias) > 2 and _norm_alnum(alias) in slot for alias in aliases)
    return False


_FLASH_CUE = re.compile(r"\bFLASH\s*POINT\b", re.I)
_FLASH_VALUE = re.compile(
    r"^\s*[:=]?\s*(?P<value>[+\u2212-]?\s*\d+(?:[.,]\d+)?)\s*"
    r"(?:°|DEG(?:REES?)?\.?)?\s*(?P<unit>C(?:ELSIUS)?|F(?:AHRENHEIT)?)\b",
    re.I,
)


def _flash_evidence(
    goods: Sequence[Mapping[str, Any]], pages: Sequence[Sequence[_Item]]
) -> list[str]:
    """The cue, sign, exact value and temperature scale must travel together."""
    expected = []
    for item in goods:
        for dg in item.get("dangerousGoods") or ():
            point = dg.get("flashPoint")
            if point is None:
                continue
            temp = point.get("temperature") or {}
            unit = {"celsius": "C", "fahrenheit": "F"}.get(temp.get("unit"))
            if temp.get("value") is None or unit is None:
                return ["flash_point_invalid"]
            expected.append((Decimal(str(temp["value"])), unit))
    printed = set()
    for items in pages:
        for text, box in items:
            if "FLASH" not in text.upper():
                continue
            for cue in _FLASH_CUE.finditer(text):
                tail = text[cue.end() :]
                match = _FLASH_VALUE.match(tail)
                if match is None:
                    match = _FLASH_VALUE.match(tail + " " + _next_wrapped_line(box, items))
                if match:
                    raw = "".join(match["value"].split()).replace("\u2212", "-").replace(",", ".")
                    printed.add((Decimal(raw), match["unit"][0].upper()))
    if set(expected) - printed:
        return ["flash_point_unwitnessed"]
    if printed - set(expected):
        return ["flash_point_omitted"]
    return []


def _material_witness(
    material: re.Pattern[str], family: re.Pattern[str], pages: Sequence[Sequence[_Item]]
) -> bool:
    """A commodity or boilerplate material word cannot qualify a package noun."""
    for items in pages:
        for text, box in items:
            for hit in material.finditer(text):
                tail = text[hit.end() :].lstrip(" -")
                if not tail:
                    tail = _next_wrapped_line(box, items)
                if family.match(tail):
                    return True
    return False


def audit_r35_post_ocr_evidence(
    target: Mapping[str, Any],
    pages_obj: Any,
) -> list[str]:
    """Audit post-OCR evidence integrity for an R35 document; returns list of failure codes."""
    if not isinstance(target, Mapping) or "pages" in target:
        raise TypeError("expected (target mapping, OCR pages), in that order")
    failures: list[str] = []
    pages_regions = _extract_pages_regions(pages_obj)
    if not pages_regions:
        return ["empty_pages"]

    n_pages = len(pages_regions)
    cover_items = pages_regions[0]

    # Collect non-legal lines across shipment pages (cover + riders, excluding legal reverse pages
    # and legal boilerplate paragraphs on cover!).
    non_legal_lines: list[str] = []
    non_legal_items: list[tuple[str, tuple[float, float, float, float]]] = []
    page_texts: list[str] = []
    shipment_pages = []
    evidence_pages = []
    for p_idx, p_items in enumerate(pages_regions):
        if p_idx > 0 and _is_legal_page(p_items):
            continue
        shipment_pages.append(p_items)
        page_texts.append("\n".join(t for t, _ in p_items))
        first = len(non_legal_items)
        for txt, bx in p_items:
            if legal := _LEGAL_BOILERPLATE_RE.search(txt):
                # Paddle can merge a signed declaration and a legal paragraph.
                # Preserve just the explicit declaration for count verification.
                if "ORIG" in txt.upper():
                    for cap in _ORIG_CAPTION_RE.finditer(txt):
                        inline = _ORIG_INLINE.match(txt[cap.end() :])
                        if inline and (cap.end() <= legal.start() or cap.start() >= legal.end()):
                            declaration = txt[cap.start() : cap.end() + inline.end()]
                            non_legal_lines.append(declaration)
                            non_legal_items.append((declaration, bx))
                continue
            non_legal_lines.append(txt)
            non_legal_items.append((txt, bx))
        evidence_pages.append(non_legal_items[first:])
    cover_non_legal_items = evidence_pages[0]
    normalized_pages = [[_norm_alnum(text) for text, _ in page] for page in evidence_pages]

    non_legal_joined = "\n".join(non_legal_lines)
    cover_non_legal_lines = [t for t, _ in cover_non_legal_items]
    cover_non_legal_joined = "\n".join(cover_non_legal_lines)

    # 1. Service Mode (top-level `target["serviceMode"]`) witnessed outside legal boilerplate!
    sm = target.get("serviceMode")
    if isinstance(sm, Mapping):
        lm = str(sm.get("loadMode") or "").strip()
        if lm:
            lm_re = _LOAD_MODE_PATTERNS.get(lm)
            if lm_re is not None and not lm_re.search(non_legal_joined):
                failures.append(f"serviceMode_loadMode_missing:{lm}")
        o_h = str(sm.get("originHandover") or "").strip()
        d_h = str(sm.get("destinationHandover") or "").strip()
        if o_h and d_h:
            o_pat = _HANDOVER_TOKEN_PATTERNS.get(o_h)
            d_pat = _HANDOVER_TOKEN_PATTERNS.get(d_h)
            if o_pat and d_pat:
                pair_re = re.compile(
                    rf"\b{o_pat}\s*(?:[/\-]|TO|\s+)\s*{d_pat}\b",
                    re.IGNORECASE,
                )
                if not pair_re.search(non_legal_joined):
                    failures.append(f"serviceMode_handover_missing:{o_h}->{d_h}")

    # 2. numberOfOriginals witness & non-contradiction
    n_orig = target.get("numberOfOriginals")
    orig_err = _check_originals_witness(
        int(n_orig) if n_orig is not None else None,
        cover_items,
        non_legal_lines,
        riders=evidence_pages[1:],
    )
    if orig_err is not None:
        failures.append(orig_err)

    # 3. Weight & volume unit witnesses (inline OR matching 1- or 2-line column header unit tag!)
    header_units_seen: set[str] = set()
    _paren_unit_line_re = re.compile(
        r"^\(\s*(?:KGS?|MT|M\.?T\.?|LBS?|CBM|M3|CFT)(?:\s*/\s*(?:KGS?|MT|M\.?T\.?|LBS?|CBM|M3|CFT))?\s*\)$",
        re.IGNORECASE,
    )
    for li, line in enumerate(non_legal_lines):
        if _HDR_UNIT_CONTEXT_RE.search(line):
            window = f"{line} {non_legal_lines[li + 1]}" if li + 1 < len(non_legal_lines) else line
            for u_name, u_re in _UNIT_REGEX.items():
                if u_re.search(window):
                    header_units_seen.add(u_name)
        elif _paren_unit_line_re.match(line.strip()):
            for u_name, u_re in _UNIT_REGEX.items():
                if u_re.search(line):
                    header_units_seen.add(u_name)

    non_legal_alnum = _norm_alnum(non_legal_joined)
    failures.extend(_flash_evidence(target.get("goodsItemDetails") or (), evidence_pages))
    ctrs_list_all = [
        c for c in (target.get("containerInformation") or []) if isinstance(c, Mapping)
    ]
    for gi, g_obj in enumerate(target.get("goodsItemDetails") or []):
        if not isinstance(g_obj, Mapping):
            continue
        for m_field, req_inline in (
            ("grossWeight", False),
            ("volume", False),
            ("netWeight", True),
        ):
            m_obj = g_obj.get(m_field)
            if isinstance(m_obj, Mapping) and m_obj.get("value") is not None and m_obj.get("unit"):
                u_str = str(m_obj["unit"]).lower()
                if not _measure_value_witnessed(
                    m_obj["value"],
                    u_str,
                    non_legal_lines,
                    header_unit_witnessed=(u_str in header_units_seen),
                    require_inline_unit=req_inline,
                    non_legal_items=non_legal_items,
                ):
                    failures.append(f"measure_unit_missing:goods[{gi}].{m_field}:{u_str}")

        # 3b. Gross-vs-Net physical consistency & explicit net-weight cue witness!
        gw_o = g_obj.get("grossWeight") if isinstance(g_obj.get("grossWeight"), Mapping) else None
        nw_o = g_obj.get("netWeight") if isinstance(g_obj.get("netWeight"), Mapping) else None
        if nw_o is not None and nw_o.get("value") is not None:
            try:
                nw_num = float(nw_o["value"])
            except (TypeError, ValueError):
                nw_num = None
            if (
                nw_num is not None
                and gw_o is not None
                and gw_o.get("value") is not None
                and str(nw_o.get("unit") or "").lower() == str(gw_o.get("unit") or "").lower()
            ):
                try:
                    gw_num = float(gw_o["value"])
                    if nw_num > gw_num + 1e-6:
                        failures.append(
                            f"net_exceeds_gross:goods[{gi}]:net={nw_num}:gross={gw_num}"
                        )
                except (TypeError, ValueError):
                    pass
            if nw_num is not None:
                nw_cue_hit = False
                for li, ln in enumerate(non_legal_lines):
                    if not _line_has_exact_measure(ln, nw_num):
                        continue
                    prev_ln = non_legal_lines[li - 1] if li > 0 else ""
                    if _NET_WT_CUE_RE.search(ln) or (
                        _NET_WT_CUE_RE.search(prev_ln) and not _GROSS_WT_CUE_RE.search(ln)
                    ):
                        nw_cue_hit = True
                        break
                if not nw_cue_hit:
                    failures.append(f"net_weight_cue_missing:goods[{gi}]:val={nw_num}")

        # 3c. Aggregate package bounded-integer witness + aggregate-vs-split conservation!
        pkg_rows = [
            pk for pk in (g_obj.get("numberAndTypeOfPackages") or []) if isinstance(pk, Mapping)
        ]
        pkg_qtys: list[int] = []
        for pi, pk in enumerate(pkg_rows):
            # Family and construction material are independent of whether a
            # quantity was printed. OTHER_PACKAGE_TYPE carries a literal noun.
            pf_raw = str(pk.get("packageFamily") or "").strip().upper()
            fam_re = _PKG_FAMILY_WITNESS_RE.get(pf_raw)
            if pf_raw == "OTHER_PACKAGE_TYPE" and pk.get("typeOfPackages"):
                fam_re = re.compile(r"\b" + re.escape(str(pk["typeOfPackages"])) + r"S?\b", re.I)
            if fam_re is not None and not fam_re.search(non_legal_joined):
                failures.append(f"package_family_unwitnessed:goods[{gi}].packages[{pi}]:{pf_raw}")
            pm_raw = str(pk.get("packageMaterial") or "").strip().upper()
            if pm_raw:
                mat_re = _PKG_MATERIAL_WITNESS_RE.get(pm_raw)
                if (
                    mat_re is None
                    or fam_re is None
                    or not _material_witness(mat_re, fam_re, evidence_pages)
                ):
                    failures.append(
                        f"package_material_unwitnessed:goods[{gi}].packages[{pi}]:{pm_raw}"
                    )
            raw_q = pk.get("packageQuantity")
            if raw_q is None:
                continue
            try:
                q_int = int(raw_q)
            except (TypeError, ValueError):
                continue
            pkg_qtys.append(q_int)
            q_pat = re.compile(rf"(?<![0-9.,]){re.escape(str(q_int))}(?![0-9.,])")
            type_toks = [
                w
                for raw_part in (
                    pk.get("typeOfPackages"),
                    pk.get("packageFamily"),
                    pk.get("packageMaterial"),
                    *(pk.get("packageQualifiers") or ()),
                )
                for w in re.findall(r"[A-Za-z]{3,}", str(raw_part or ""))
                if w.upper() not in ("AND", "THE", "FOR", "WITH")
            ]
            q_witnessed = False
            for li, ln in enumerate(non_legal_lines):
                us_ln, _ = _normalize_numeric_candidates(ln)
                if not q_pat.search(us_ln):
                    continue
                if _PKG_CONTEXT_RE.search(ln):
                    q_witnessed = True
                    break
                if type_toks and any(
                    re.search(rf"\b{re.escape(t[:4])}", ln, re.I) for t in type_toks
                ):
                    q_witnessed = True
                    break
                # Standalone numeric cell in a narrow packages column (exclude `PAGE k OF N`!)
                if re.fullmatch(r"\s*[\d,]+\s*", ln) and not (
                    li > 0 and re.search(r"\bPAGE\b", non_legal_lines[li - 1], re.I)
                ):
                    q_witnessed = True
                    break
                # Wrapped 2-line package cell (`611\nCARTONS`) or spatially below in same column
                if li + 1 < len(non_legal_lines) and (
                    _PKG_CONTEXT_RE.search(non_legal_lines[li + 1])
                    or (
                        type_toks
                        and any(
                            re.search(rf"\b{re.escape(t[:4])}", non_legal_lines[li + 1], re.I)
                            for t in type_toks
                        )
                    )
                ):
                    q_witnessed = True
                    break
                if li < len(non_legal_items):
                    vx1, _vy1, vx2, vy2 = non_legal_items[li][1]
                    for u_txt, (ux1, uy1, ux2, _uy2) in non_legal_items:
                        if (
                            (uy1 >= vy2 - 0.004)
                            and (uy1 <= vy2 + 0.030)
                            and (min(vx2, ux2) - max(vx1, ux1) > 0.005)
                            and (
                                _PKG_CONTEXT_RE.search(u_txt)
                                or (
                                    type_toks
                                    and any(
                                        re.search(rf"\b{re.escape(t[:4])}", u_txt, re.I)
                                        for t in type_toks
                                    )
                                )
                            )
                        ):
                            q_witnessed = True
                            break
                    if q_witnessed:
                        break
            if not q_witnessed:
                failures.append(f"package_qty_unwitnessed:goods[{gi}].packages[{pi}]:qty={q_int}")

        # 3c-iii. Explicit "in 200L steel drums" or "packed in plywood
        # cases" binds the material to that level even when the phrase is
        # part of a verbatim description. A commodity name alone does not.
        if pkg_rows:
            desc_u = str(g_obj.get("description") or "").upper()
            for match in _MATERIAL_PHRASE.finditer(non_legal_joined):
                phrase = match[0].upper()
                if phrase in desc_u and not _PACKED_IN.search(desc_u.partition(phrase)[0]):
                    continue
                matching = [
                    pk
                    for pk in pkg_rows
                    if (family := _PKG_FAMILY_WITNESS_RE.get(str(pk.get("packageFamily"))))
                    and family.fullmatch(match["family"])
                ]
                if not any(pk.get("packageMaterial") for pk in matching or pkg_rows):
                    failures.append(f"omitted_package_material_printed:goods[{gi}]:{phrase}")
                    break

        split_rows = [
            pl
            for pl in (g_obj.get("splitGoodsPlacement") or [])
            if isinstance(pl, Mapping) and pl.get("packageQuantity") is not None
        ]
        if pkg_qtys and len(split_rows) >= 1 and len(split_rows) == len(ctrs_list_all):
            split_sum = sum(int(pl["packageQuantity"]) for pl in split_rows)
            if (split_sum not in pkg_qtys) and (sum(pkg_qtys) != split_sum):
                failures.append(
                    f"package_aggregate_split_mismatch:goods[{gi}]:pkgs={pkg_qtys}:split_sum={split_sum}"
                )

        # 3d. Ordered `marksAndNumbers` sequence check (catches reversed-word marks while
        #     preserving multi-line wrapped marks across narrow cargo columns!).
        def _mark_ordered_in_pages(mark_str: str) -> bool:
            mk_norm = _norm_alnum(mark_str)
            if len(mk_norm) < 3:
                return True
            if mk_norm in non_legal_alnum:
                return True
            words = [_norm_alnum(w) for w in mark_str.split() if _norm_alnum(w)]
            if len(words) < 2:
                return False
            # Check ordered subsequence inside a vertically-aligned column on any non-legal page
            for p_items_m in shipment_pages:
                # Try matching starting from each occurrence of words[0] in the same x1 column band
                w0 = words[0]
                for si, (stxt, sbx) in enumerate(p_items_m):
                    st_n = _norm_alnum(stxt)
                    p0 = st_n.find(w0)
                    if p0 < 0:
                        continue
                    anchor_x1 = sbx[0]
                    cur_li = si
                    cur_pos = p0 + len(w0)
                    matched_all = True
                    for nxt_w in words[1:]:
                        found_w = False
                        # Search remainder of current line first, then subsequent lines in same col
                        rem_cur = _norm_alnum(p_items_m[cur_li][0])[cur_pos:]
                        rel = rem_cur.find(nxt_w)
                        if rel >= 0:
                            cur_pos += rel + len(nxt_w)
                            found_w = True
                        else:
                            for ni in range(cur_li + 1, min(len(p_items_m), cur_li + 16)):
                                ntxt, nbx = p_items_m[ni]
                                if abs(nbx[0] - anchor_x1) > 0.12:
                                    continue
                                if nbx[1] - p_items_m[cur_li][1][3] > 0.035:
                                    break
                                nt_n = _norm_alnum(ntxt)
                                np_pos = nt_n.find(nxt_w)
                                if np_pos >= 0:
                                    cur_li = ni
                                    cur_pos = np_pos + len(nxt_w)
                                    found_w = True
                                    break
                        if not found_w:
                            matched_all = False
                            break
                    if matched_all:
                        return True
            return False

        for mi, mk in enumerate(g_obj.get("marksAndNumbers") or []):
            if not _mark_ordered_in_pages(str(mk or "")):
                failures.append(f"marks_span_missing:goods[{gi}].marks[{mi}]")

        # 3e. Bidirectional description check (witness non-null desc; catch null-desc leaks).
        desc_val = str(g_obj.get("description") or "").strip()
        if not desc_val:
            for ln in non_legal_lines:
                m_dl = re.match(
                    r"^\s*DESCRIPTION\s+OF\s+GOODS(?:\s*\(CONTINUED\))?\s*:\s*(.+)$",
                    ln,
                    re.IGNORECASE,
                )
                if m_dl:
                    tail = m_dl.group(1).strip()
                    if len(_norm_alnum(tail)) >= 10 and not re.search(
                        r"\b(?:AS\s+PER|SEE\s+ATTACHED|CONTINUED|RIDER|NONE|N/?A)\b",
                        tail,
                        re.IGNORECASE,
                    ):
                        failures.append(f"omitted_description_printed:goods[{gi}]")
                        break
        else:
            desc_toks = [t for t in re.findall(r"[a-z0-9]{4,}", desc_val.lower())]
            if len(desc_toks) >= 2:
                hit_toks = sum(1 for t in desc_toks if t in non_legal_alnum)
                if hit_toks / len(desc_toks) < 0.60:
                    failures.append(f"description_text_missing:goods[{gi}]")

    # 4. Per-container equipmentIdentifier, row-band relational checks (seals, split qty,
    #    distinct sizeType), and VGM unit witnesses.
    ctrs_list = [c for c in (target.get("containerInformation") or []) if isinstance(c, Mapping)]
    eq_norms_all = [_norm_alnum(str(c.get("equipmentIdentifier") or "").strip()) for c in ctrs_list]
    distinct_st_pairs = {
        (str(c.get("sizeCategory") or ""), str(c.get("typeCategory") or ""))
        for c in ctrs_list
        if c.get("sizeCategory") or c.get("typeCategory")
    }
    placements_by_eq_norm: dict[str, list[Mapping[str, Any]]] = {}
    for g_obj in target.get("goodsItemDetails") or []:
        if not isinstance(g_obj, Mapping):
            continue
        for pl in g_obj.get("splitGoodsPlacement") or []:
            if isinstance(pl, Mapping) and pl.get("equipmentIdentifier"):
                placements_by_eq_norm.setdefault(
                    _norm_alnum(str(pl["equipmentIdentifier"])), []
                ).append(pl)

    # Localize vertical row bands per container ID across non-legal pages (both multi-container
    # and singleton manifests; tight band enforces singleton `splitGoodsPlacement` locality while
    # wider band permits multi-line wrapped seals below a lone container ID).
    row_bands_by_eq: dict[str, list[str]] = {}
    tight_bands_by_eq: dict[str, list[str]] = {}
    seal_bands_by_eq: dict[str, list[str]] = {}
    if len(ctrs_list) >= 1:
        for p_items, norm_items in zip(evidence_pages, normalized_pages, strict=True):
            hits: list[tuple[float, float, str]] = []
            for (_, (_x1, y1, _x2, y2)), tn in zip(p_items, norm_items, strict=True):
                if not tn:
                    continue
                yc = 0.5 * (y1 + y2)
                bh = max(0.005, y2 - y1)
                for en in eq_norms_all:
                    if en and en in tn:
                        hits.append((yc, bh, en))
            hits.sort(key=lambda t: t[0])
            for hi, (yc, bh, en) in enumerate(hits):
                y_lo = yc - max(0.65 * bh, 0.008)
                # Next strictly-lower container ID defines the bottom boundary of this row band
                next_hit = next(
                    (
                        (nyc, nbh)
                        for nyc, nbh, nen in hits[hi + 1 :]
                        if nen != en and nyc > yc + 0.35 * bh
                    ),
                    None,
                )
                # Stop tight singleton band BEFORE any summary/totals line (fixes 4/10 nested
                # swaps where summary totals 3.9-4.6 box heights below satisfied a split!).
                summary_y = min(
                    (
                        0.5 * (ry1 + ry2)
                        for t, (_rx1, ry1, _rx2, ry2) in p_items
                        if 0.5 * (ry1 + ry2) > yc + 0.5 * bh and _SUMMARY_TOTAL_LINE_RE.search(t)
                    ),
                    default=1.0,
                )
                y_hi = (
                    next_hit[0] - max(0.45 * next_hit[1], 0.005)
                    if next_hit is not None
                    else min(1.0, yc + max(10.0 * bh, 0.085))
                )
                y_hi_tight = (
                    y_hi
                    if next_hit is not None
                    else min(1.0, summary_y - 0.004, yc + max(2.8 * bh, 0.030))
                )
                row_items = [
                    item for item in p_items if y_lo <= (item[1][1] + item[1][3]) / 2 <= y_hi
                ]
                band_str = "\n".join(t for t, _ in row_items)
                # A terminal "SEAL:" can wrap onto the next line. Join only
                # that column, never the next unrelated weight in Paddle order.
                wrapped = [
                    text + " " + _next_wrapped_line(box, row_items)
                    for text, box in row_items
                    if text.endswith((":", "#", "-")) and _WRAPPED_SEAL_CAP.search(text)
                ]
                seal_band = "\n".join([band_str, *wrapped]) if wrapped else band_str
                seal_bands_by_eq.setdefault(en, []).append(seal_band)
                tight_str = "\n".join(
                    t
                    for t, (_rx1, ry1, _rx2, ry2) in p_items
                    if y_lo <= 0.5 * (ry1 + ry2) <= y_hi_tight
                )
                row_bands_by_eq.setdefault(en, []).append(band_str)
                tight_bands_by_eq.setdefault(en, []).append(tight_str)

    for ci, ctr in enumerate(ctrs_list):
        eq_id = str(ctr.get("equipmentIdentifier") or "").strip()
        eq_norm = _norm_alnum(eq_id)
        matching_page_texts = [pt for pt in page_texts if eq_norm and eq_norm in _norm_alnum(pt)]
        if eq_norm and not matching_page_texts:
            failures.append(f"container_id_missing:container[{ci}]")
        s_cat = ctr.get("sizeCategory")
        t_cat = ctr.get("typeCategory")
        bands = row_bands_by_eq.get(eq_norm, [])
        tight_bands = tight_bands_by_eq.get(eq_norm, [])
        if s_cat or t_cat:
            search_scope = (
                "\n".join(matching_page_texts) if matching_page_texts else non_legal_joined
            )
            if not _size_type_witness_in_text(
                str(s_cat) if s_cat else None,
                str(t_cat) if t_cat else None,
                search_scope,
            ):
                failures.append(f"container_sizeType_missing:container[{ci}]:{s_cat}/{t_cat}")
            elif (
                len(distinct_st_pairs) >= 2
                and bands
                and not any(
                    _size_type_witness_in_text(
                        str(s_cat) if s_cat else None,
                        str(t_cat) if t_cat else None,
                        b_txt,
                    )
                    for b_txt in bands
                )
            ):
                failures.append(f"container_sizeType_row_mismatch:container[{ci}]:{s_cat}/{t_cat}")

        # Row-band seal association check across multi-container manifests
        if len(ctrs_list) >= 2 and bands:
            for si, seal in enumerate(ctr.get("seals") or []):
                sn = _norm_alnum(str(seal.get("sealNumber") or "").strip())
                if sn and not any(sn in _norm_alnum(b_txt) for b_txt in bands):
                    failures.append(f"container_seal_row_mismatch:container[{ci}].seals[{si}]")

        # Row-band splitGoodsPlacement packageQuantity check for BOTH singleton & multi-container!
        if len(placements_by_eq_norm) >= 1 and eq_norm in placements_by_eq_norm:
            qty_bands = tight_bands if len(ctrs_list) == 1 else bands
            if qty_bands:
                for pl in placements_by_eq_norm[eq_norm]:
                    qty = pl.get("packageQuantity")
                    if qty is None:
                        continue
                    q_pat = re.compile(rf"(?<![0-9.,]){re.escape(str(qty))}(?![0-9.,])")
                    if not any(
                        q_pat.search(_normalize_numeric_candidates(b_txt)[0]) for b_txt in qty_bands
                    ):
                        failures.append(f"container_qty_row_mismatch:container[{ci}]:qty={qty}")

        vgm = ctr.get("verifiedGrossMass")
        if isinstance(vgm, Mapping) and vgm.get("value") is not None and vgm.get("unit"):
            u_str = str(vgm["unit"]).lower()
            if not _measure_value_witnessed(
                vgm["value"],
                u_str,
                non_legal_lines,
                header_unit_witnessed=False,
                require_inline_unit=True,
                non_legal_items=non_legal_items,
            ):
                failures.append(f"measure_unit_missing:container[{ci}].verifiedGrossMass:{u_str}")

        # 4b. Reefer temperature setpoint witness (`9/9` semantics.md)
        t_sp = ctr.get("temperatureSetpoint")
        if isinstance(t_sp, Mapping) and t_sp.get("value") is not None:
            try:
                t_val = float(t_sp["value"])
                t_abs = abs(t_val)
                t_int_s = f"{t_abs:.0f}" if abs(t_abs - round(t_abs)) < 1e-4 else f"{t_abs:.1f}"
                sign_pat = r"(?:[-\u2212]|MINUS\s+)" if t_val < 0 else r"(?:\+|PLUS\s+)?"
                temp_re = re.compile(
                    rf"{sign_pat}{re.escape(t_int_s)}(?:\.0)?\s*(?:°|DEG(?:REES?)?\.?)?\s*(?:C|F|CELSIUS|FAHRENHEIT)\b",
                    re.IGNORECASE,
                )
                if not temp_re.search(non_legal_joined):
                    failures.append(f"reefer_setpoint_unwitnessed:container[{ci}]:val={t_val}")
            except (TypeError, ValueError):
                pass

    # 4c. Seal-list omission check (`124/124` semantics.md): explicit `SEAL: <token>` in a
    # container band missing from `target["containerInformation"][*]["seals"]`!
    all_target_seals_norm = {
        _norm_alnum(str(s.get("sealNumber") or ""))
        for c in ctrs_list
        for s in (c.get("seals") or [])
        if isinstance(s, Mapping) and s.get("sealNumber")
    }
    _known_non_seal_norms = {
        _norm_alnum(str(target.get("billOfLadingNumber") or "")),
        _norm_alnum(str(target.get("bookingNumber") or "")),
        *eq_norms_all,
    }
    _seal_stop_words = frozenset(
        {
            "NUMBER",
            "CARRIER",
            "SHIPPER",
            "CUSTOMS",
            "SEALED",
            "INTACT",
            "BROKEN",
            "UNKNOWN",
            "ATTACHED",
        }
    )
    for eq_n, b_list in seal_bands_by_eq.items():
        if not eq_n:
            continue
        for b_txt in b_list:
            for m_sl in _EXPLICIT_SEAL_SCAN_RE.finditer(b_txt):
                cand_raw = m_sl.group(1).strip().upper()
                cand_norm = _norm_alnum(cand_raw)
                if (
                    len(cand_norm) < 5
                    or cand_raw in _seal_stop_words
                    or not any(ch.isdigit() for ch in cand_norm)
                    or cand_norm in _known_non_seal_norms
                ):
                    continue
                if cand_norm not in all_target_seals_norm:
                    failures.append(f"omitted_seal_printed:{cand_raw}")
                    break
            else:
                continue
            break

    # 4d. Mixed-additive package family conservation (`pair.md`): when a shipment sums 2+
    # distinct specific package families into container splits, reject if every container row
    # prints ONLY pkg_rows[0]'s specific family noun!
    for gi, g_obj in enumerate(target.get("goodsItemDetails") or []):
        if not isinstance(g_obj, Mapping):
            continue
        p_rows = [
            pk for pk in (g_obj.get("numberAndTypeOfPackages") or []) if isinstance(pk, Mapping)
        ]
        fams = [
            str(pk.get("packageFamily") or "").upper() for pk in p_rows if pk.get("packageFamily")
        ]
        qtys = [
            int(pk["packageQuantity"]) for pk in p_rows if pk.get("packageQuantity") is not None
        ]
        spls = [
            int(pl["packageQuantity"])
            for pl in (g_obj.get("splitGoodsPlacement") or [])
            if isinstance(pl, Mapping) and pl.get("packageQuantity") is not None
        ]
        if (
            len(set(fams)) >= 2
            and len(qtys) >= 2
            and len(spls) >= 2
            and sum(spls) == sum(qtys)
            and sum(spls) not in qtys
            and fams[0] not in ("PACKAGE", "PIECE", "UNIT", "OTHER_PACKAGE_TYPE")
        ):
            fam0_re = _PKG_FAMILY_WITNESS_RE.get(fams[0])
            if fam0_re is not None and row_bands_by_eq:
                # Check if EVERY container row's split quantity is directly tagged with fam0 alone
                bad_rows = 0
                for eq_n, pl_list in placements_by_eq_norm.items():
                    q_row = pl_list[0].get("packageQuantity")
                    if q_row is None:
                        continue
                    b_joined = "\n".join(row_bands_by_eq.get(eq_n, ()))
                    if re.search(
                        rf"\b{re.escape(str(int(q_row)))}\s+{fam0_re.pattern}", b_joined, re.I
                    ):
                        bad_rows += 1
                if bad_rows == len(placements_by_eq_norm) and bad_rows >= 2:
                    failures.append(
                        f"mixed_additive_pkg_family_misattribution:goods[{gi}]:{fams[0]}"
                    )

    # 5. Freight paymentArrangement non-contradiction & paymentPlace witness
    frt = target.get("freight")
    if isinstance(frt, Mapping):
        arr = str(frt.get("paymentArrangement") or "").strip().lower()
        has_prepaid_decl = bool(_PREPAID_DECL_RE.search(cover_non_legal_joined))
        has_collect_decl = bool(_COLLECT_DECL_RE.search(cover_non_legal_joined))
        if not arr:
            if has_prepaid_decl or has_collect_decl:
                failures.append(
                    "freight_contradiction:arrangement_none_but_prepaid_or_collect_text"
                )
            else:
                # Reject if PREPAID/COLLECT column header has monetary amounts directly below!
                for txt, (hx1, _hy1, hx2, hy2) in cover_items:
                    t_up = txt.strip().upper()
                    if t_up in ("PREPAID", "COLLECT"):
                        for v_txt, (vx1, vy1, vx2, _vy2) in cover_items:
                            vcx = 0.5 * (vx1 + vx2)
                            if (
                                vy1 > hy2 - 0.002
                                and vy1 < hy2 + 0.16
                                and hx1 - 0.002 <= vcx <= hx2 + 0.002
                                and min(hx2, vx2) - max(hx1, vx1) > 0.003
                                and _MONEY_RE.search(v_txt)
                            ):
                                failures.append(
                                    f"freight_contradiction:arrangement_none_but_{t_up.lower()}_amount"
                                )
                                break
        elif arr == "prepaid" and has_collect_decl and not has_prepaid_decl:
            failures.append("freight_contradiction:expected_prepaid_got_collect")
        elif arr == "collect" and has_prepaid_decl and not has_collect_decl:
            failures.append("freight_contradiction:expected_collect_got_prepaid")

        # Paired PREPAID / COLLECT column-alignment audit on cover freight grids:
        # catches heading reversals or amounts populated strictly under the opposite column!
        if arr in ("prepaid", "collect"):
            pre_hdrs = [bx for txt, bx in cover_items if txt.strip().upper() == "PREPAID"]
            col_hdrs = [bx for txt, bx in cover_items if txt.strip().upper() == "COLLECT"]
            for phx1, phy1, phx2, phy2 in pre_hdrs:
                ph_yc = 0.5 * (phy1 + phy2)
                ph_xc = 0.5 * (phx1 + phx2)
                for chx1, chy1, chx2, chy2 in col_hdrs:
                    ch_yc = 0.5 * (chy1 + chy2)
                    ch_xc = 0.5 * (chx1 + chx2)
                    sep_x = abs(ch_xc - ph_xc)
                    if abs(ph_yc - ch_yc) > 0.015 or sep_x < 0.03:
                        continue
                    half_band = max(0.045, 0.48 * sep_x)
                    hy_bot = max(phy2, chy2)
                    pre_amts = 0
                    col_amts = 0
                    for v_txt, (vx1, vy1, vx2, _vy2) in cover_items:
                        if not (hy_bot - 0.002 <= vy1 <= hy_bot + 0.22):
                            continue
                        if not _MONEY_RE.search(v_txt):
                            continue
                        vcx = 0.5 * (vx1 + vx2)
                        dp = abs(vcx - ph_xc)
                        dc = abs(vcx - ch_xc)
                        if min(dp, dc) > half_band:
                            continue
                        if dp < dc:
                            pre_amts += 1
                        elif dc < dp:
                            col_amts += 1
                    if arr == "prepaid" and col_amts > 0 and pre_amts == 0:
                        failures.append(
                            "freight_grid_column_contradiction:expected_prepaid_got_collect_col"
                        )
                    elif arr == "collect" and pre_amts > 0 and col_amts == 0:
                        failures.append(
                            "freight_grid_column_contradiction:expected_collect_got_prepaid_col"
                        )
                    break

        pp = frt.get("paymentPlace")
        if isinstance(pp, Mapping) and pp.get("name"):
            pp_norm = _norm_alnum(str(pp["name"]))
            if pp_norm and pp_norm not in _norm_alnum(non_legal_joined):
                failures.append("freight_paymentPlace_missing")

    # 5a. Cover Page 0 core presence, B/L number, distinct owned Booking number, and explicit SCAC
    cover_non_legal_alnum = _norm_alnum(cover_non_legal_joined)
    bl_raw = str(target.get("billOfLadingNumber") or "").strip()
    bk_raw = str(target.get("bookingNumber") or "").strip()
    bl_norm = _norm_alnum(bl_raw)
    bk_norm = _norm_alnum(bk_raw)
    if bl_norm:
        # A B/L witness may wrap in its column on the cover.
        bl_on_cover = False
        for li_c, (ct_c, cbx_c) in enumerate(cover_items):
            if _LEGAL_BOILERPLATE_RE.search(ct_c):
                continue
            if bl_norm in _norm_alnum(ct_c):
                bl_on_cover = True
                break
            # Permit narrow vertical wrap strictly inside the SAME column (`abs(dx1) <= 0.04`)
            if li_c + 1 < len(cover_items):
                nt_c, nbx_c = cover_items[li_c + 1]
                if (
                    abs(nbx_c[0] - cbx_c[0]) <= 0.04
                    and 0.0 <= nbx_c[1] - cbx_c[3] <= 0.015
                    and bl_norm in _norm_alnum(ct_c + nt_c)
                ):
                    bl_on_cover = True
                    break
        if not bl_on_cover:
            failures.append("bl_number_missing_on_cover")
    if bk_norm:
        if bk_norm not in non_legal_alnum:
            failures.append("booking_number_missing")
        if not _BOOKING_CUE_RE.search(non_legal_joined):
            failures.append("booking_cue_missing")

        def _is_id_caption(txt: str, cap_re: re.Pattern[str], other_re: re.Pattern[str]) -> bool:
            s = txt.strip()
            if len(s) > 65 or not cap_re.search(s):
                return False
            return not bool(other_re.search(s))

        bl_caps = [
            (txt, bx)
            for txt, bx in cover_items
            if _is_id_caption(txt, _BL_NO_CAPTION_RE, _BOOKING_CUE_RE)
        ]
        bk_caps = [
            (txt, bx)
            for txt, bx in cover_items
            if _is_id_caption(txt, _BOOKING_CUE_RE, _BL_NO_CAPTION_RE)
        ]

        def _id_cap_dist(
            cap_box: tuple[float, float, float, float],
            val_box: tuple[float, float, float, float],
        ) -> float | None:
            cx1, cy1, cx2, cy2 = cap_box
            rx1, ry1, _rx2, ry2 = val_box
            c_yc = 0.5 * (cy1 + cy2)
            r_yc = 0.5 * (ry1 + ry2)
            is_under = (
                (cy2 - 0.004 <= ry1 <= cy2 + 0.055) and (rx1 >= cx1 - 0.03) and (rx1 <= cx2 + 0.04)
            )
            is_beside = (
                ry2 >= cy1 and abs(r_yc - c_yc) <= 0.015 and (cx2 - 0.006 <= rx1 <= cx2 + 0.16)
            )
            choices = []
            if is_under:
                choices.append(abs(rx1 - cx1) * 1.4 + max(0.0, ry1 - cy2))
            if is_beside:
                choices.append(max(0.0, rx1 - cx2) + abs(r_yc - c_yc) * 2.0)
            return min(choices, default=None)

        bl_chunks: list[str] = []
        bk_chunks: list[str] = []
        for ln in non_legal_lines:
            has_bl_c = bool(_BL_NO_CAPTION_RE.search(ln))
            has_bk_c = bool(_BOOKING_CUE_RE.search(ln))
            if has_bl_c and not has_bk_c:
                m_b = _BL_NO_CAPTION_RE.search(ln)
                if m_b is not None and len(_norm_alnum(ln[m_b.end() :])) >= 4:
                    bl_chunks.append(ln[m_b.end() :])
            elif has_bk_c and not has_bl_c:
                m_k = _BOOKING_CUE_RE.search(ln)
                tail_k = ln[m_k.end() :] if m_k is not None else ""
                if len(_norm_alnum(tail_k)) >= 4:
                    bk_chunks.append(tail_k)

            elif has_bk_c and has_bl_c:
                # A line may combine both references. Keep the two payloads separate.
                m_b = _BL_NO_CAPTION_RE.search(ln)
                m_k = _BOOKING_CUE_RE.search(ln)
                if m_b and m_k:
                    bl_chunks.append(
                        ln[m_b.end() : m_k.start() if m_b.start() < m_k.start() else None]
                    )
                    bk_chunks.append(
                        ln[m_k.end() : m_b.start() if m_k.start() < m_b.start() else None]
                    )

        for r_txt, r_bx in cover_non_legal_items:
            if _BL_NO_CAPTION_RE.search(r_txt) or _BOOKING_CUE_RE.search(r_txt):
                continue
            d_bl = min(
                (d for _, cbx in bl_caps if (d := _id_cap_dist(cbx, r_bx)) is not None),
                default=None,
            )
            d_bk = min(
                (d for _, cbx in bk_caps if (d := _id_cap_dist(cbx, r_bx)) is not None),
                default=None,
            )
            if d_bl is not None and (d_bk is None or d_bl + 0.003 < d_bk):
                bl_chunks.append(r_txt)
            elif d_bk is not None and (d_bl is None or d_bk + 0.003 < d_bl):
                bk_chunks.append(r_txt)

        bl_slot = _norm_alnum(" ".join(bl_chunks))
        bk_slot = _norm_alnum(" ".join(bk_chunks))

        # Require `bookingNumber` to actually appear in an OWNED booking slot/line!
        # Closes `46/46` false booking with unrelated cue, `29/29` nested swap, `75/75`
        # replacing distinct booking with B/L, and `15/15` deleting standalone nested booking!
        if len(bk_norm) >= 4:
            if bl_norm and bl_norm == bk_norm and non_legal_alnum.count(bl_norm) < 2:
                failures.append("booking_not_in_owned_slot")
            if bk_slot and bk_norm not in bk_slot:
                failures.append("booking_not_in_owned_slot")
            elif not bk_slot:
                failures.append("booking_owned_slot_empty")
            if bl_norm and bl_norm != bk_norm:
                if bl_norm not in bk_norm and bk_norm not in bl_norm:
                    if bl_slot and (bk_norm in bl_slot) and (bl_norm not in bl_slot):
                        failures.append("bl_booking_swap:bl_slot_has_booking")
                    if bk_slot and (bl_norm in bk_slot) and (bk_norm not in bk_slot):
                        failures.append("bl_booking_swap:booking_slot_has_bl")
                elif bl_norm in bk_norm:
                    # If the shorter B/L is a suffix of the booking, it still
                    # needs its own occurrence. In a Paddle-fused pair the
                    # booking must follow its caption before the B/L.
                    if (
                        bl_norm not in cover_non_legal_alnum.replace(bk_norm, "")
                        or any(
                            _norm_alnum(chunk).startswith(bl_norm + bk_norm) for chunk in bk_chunks
                        )
                        or (
                            bl_slot
                            and bk_norm in bl_slot
                            and bl_norm not in bl_slot.replace(bk_norm, "")
                        )
                    ):
                        failures.append("bl_booking_swap:nested_bl")
                elif bk_norm in bl_norm:
                    # Nested booking (e.g. `123456` inside B/L `ABCD123456`): require a standalone
                    # booking occurrence outside `bl_norm` in the owned booking slot!
                    bk_slot_stripped = bk_slot.replace(bl_norm, "")
                    if bk_norm not in bk_slot_stripped:
                        failures.append("nested_booking_missing_standalone_occurrence")

    tr_obj = target.get("transport") or {}
    if isinstance(tr_obj, Mapping):
        # Cover Page 0 vessel witness
        v_raw = str(tr_obj.get("vesselName") or "").strip()
        v_norm = _norm_alnum(v_raw)
        if not v_norm and _has_entered_vessel(cover_non_legal_items, tr_obj):
            failures.append("vessel_omitted")
        if (
            len(v_norm) >= 4
            and not _wrapped_witness(v_norm, cover_non_legal_items, normalized_pages[0])
            and not _attached_vessel(
                v_norm, _norm_alnum(str(tr_obj.get("voyageNumber") or "")), bl_norm, evidence_pages
            )
        ):
            failures.append("vessel_missing_on_cover")

        # Require EXPLICIT SCAC heading (`2/44`, `31/31` policy compliance!)
        scac_val = str(tr_obj.get("carrierCode") or "").strip().upper()
        if len(scac_val) >= 2 and scac_val.isalpha():
            scac_tok_re = re.compile(rf"(?<![A-Z0-9]){re.escape(scac_val)}(?![A-Z0-9])", re.I)
            has_cued_scac = False
            for li, ln in enumerate(non_legal_lines):
                if _SCAC_CUE_RE.search(ln):
                    win = f"{ln} {non_legal_lines[li + 1]}" if li + 1 < len(non_legal_lines) else ln
                    if scac_tok_re.search(win):
                        has_cued_scac = True
                        break
            if not has_cued_scac:
                # Also accept spatially directly below/beside an explicit `SCAC` caption box
                scac_caps = [bx for txt, bx in cover_items if _SCAC_CUE_RE.search(txt)]
                for cx1, cy1, cx2, cy2 in scac_caps:
                    c_yc = 0.5 * (cy1 + cy2)
                    for r_txt, (rx1, ry1, _rx2, ry2) in cover_items:
                        if not scac_tok_re.search(r_txt):
                            continue
                        r_yc = 0.5 * (ry1 + ry2)
                        near_under = (
                            (cy2 - 0.004 <= ry1 <= cy2 + 0.045)
                            and (rx1 >= cx1 - 0.025)
                            and (rx1 <= cx2 + 0.03)
                        )
                        near_beside = abs(r_yc - c_yc) <= 0.015 and (
                            cx2 - 0.005 <= rx1 <= cx2 + 0.10
                        )
                        if near_under or near_beside:
                            has_cued_scac = True
                            break
                    if has_cued_scac:
                        break
            if not has_cued_scac:
                failures.append(f"carrier_scac_heading_missing:{scac_val}")

    # Separate the issue date, shipped-on-board date and invoice dates.
    iss_raw = str(target.get("issueDate") or "").strip()
    sob_raw = str(target.get("shippedOnBoardDate") or "").strip()
    iss_re = _date_surface_regex(iss_raw) if iss_raw else None
    sob_re = _date_surface_regex(sob_raw) if sob_raw else None
    sob_cap_boxes = [bx for txt, bx in cover_items if _SOB_CUE_RE.search(txt)]
    iss_cap_boxes = [bx for txt, bx in cover_items if _ISSUE_DATE_CUE_RE.search(txt)]

    def _date_distance(bx: _Box, caps: Sequence[_Box]) -> float:
        # Prefer alignment with the caption baseline over a different field
        # on the following line that also intersects the old proximity window.
        rx1, ry1, _, ry2 = bx
        r_yc = 0.5 * (ry1 + ry2)
        best = float("inf")
        for cx1, cy1, cx2, cy2 in caps:
            c_yc = 0.5 * (cy1 + cy2)
            if (cy2 - 0.004 <= ry1 <= cy2 + 0.055) and (cx1 - 0.03 <= rx1 <= cx2 + 0.04):
                best = min(best, abs(rx1 - cx1) + max(0.0, ry1 - cy2))
            if abs(r_yc - c_yc) <= 0.015 and (cx2 - 0.005 <= rx1 <= cx2 + 0.14):
                best = min(best, max(0.0, rx1 - cx2) + abs(r_yc - c_yc) * 2)
        return best

    def _date_hits(pattern: re.Pattern[str]) -> list[tuple[int, str, _Box]]:
        hits = [
            (li, non_legal_lines[li], non_legal_items[li][1])
            for li in range(len(non_legal_lines))
            if pattern.search(non_legal_lines[li])
        ]
        if hits:
            return hits
        # The clerk wraps even dates in a narrow field ("28 APRIL" / "2023").
        # Join just the next physical line and insist the match spans the split.
        offset = 0
        for items in evidence_pages:
            for index, (text, box) in enumerate(items):
                following = _next_wrapped_line(box, items)
                if following:
                    joined = text + " " + following
                    if (m := pattern.search(joined)) and m.start() < len(text) < m.end():
                        hits.append((offset + index, joined, box))
            offset += len(items)
        return hits

    def _merged_date_columns(text: str, box: _Box) -> bool:
        # Paddle sometimes fuses the two values under neighboring, aligned
        # on-board and issue captions. Preserve their order and require both
        # anchors. An on-board prefix does not own the following issue date.
        if not iss_re or not sob_re or iss_raw == sob_raw or not _SOB_CUE_RE.match(text):
            return False
        issue = iss_re.search(text)
        onboard = sob_re.search(text)
        if not issue or not onboard or onboard.end() > issue.start():
            return False
        if text[onboard.end() : issue.start()].strip() or text[issue.end() :].strip():
            return False
        left, top, right, bottom = box
        height = bottom - top
        return any(
            abs(s[0] - left) <= height
            and left < s[2] < i[0] < right
            and 0 <= top - s[3] <= height
            and 0 <= top - i[3] <= height
            for s in sob_cap_boxes
            for i in iss_cap_boxes
        )

    if iss_re is not None:
        iss_hits = _date_hits(iss_re)
        if not iss_hits:
            failures.append(f"issueDate_unwitnessed:{iss_raw}")
        else:
            non_inv_hits = [h for h in iss_hits if not _INVOICE_LINE_RE.search(h[1])]
            if not non_inv_hits:
                failures.append(f"issueDate_only_on_invoice_line:{iss_raw}")
            elif sob_raw and sob_raw != iss_raw:
                # Distinct issueDate must not appear EXCLUSIVELY under a Shipped-On-Board cue!
                has_non_sob_issue = False
                for li_h, ln_h, bx_h in non_inv_hits:
                    prev_h = non_legal_lines[li_h - 1] if li_h > 0 else ""
                    nearer_issue = _date_distance(bx_h, iss_cap_boxes) < _date_distance(
                        bx_h, sob_cap_boxes
                    )
                    is_sob_only = not _merged_date_columns(ln_h, bx_h) and (
                        bool(_SOB_CUE_RE.search(ln_h))
                        or (
                            bool(_SOB_CUE_RE.search(prev_h))
                            and not _ISSUE_DATE_CUE_RE.search(ln_h)
                            and not nearer_issue
                        )
                        or (
                            _date_distance(bx_h, sob_cap_boxes)
                            < _date_distance(bx_h, iss_cap_boxes)
                        )
                    )
                    if not is_sob_only:
                        has_non_sob_issue = True
                        break
                if not has_non_sob_issue:
                    failures.append(f"issueDate_swapped_into_sob_only:{iss_raw}")

    if sob_re is not None:
        sob_hits = _date_hits(sob_re)
        if not sob_hits:
            failures.append(f"shippedOnBoardDate_unwitnessed:{sob_raw}")
        else:
            has_sob_cued = False
            for li_h, ln_h, bx_h in sob_hits:
                if _INVOICE_LINE_RE.search(ln_h):
                    continue
                prev_h = non_legal_lines[li_h - 1] if li_h > 0 else ""
                if (
                    iss_raw
                    and iss_raw != sob_raw
                    and not _SOB_CUE_RE.search(ln_h)
                    and (
                        _ISSUE_DATE_CUE_RE.search(ln_h)
                        or (
                            _date_distance(bx_h, iss_cap_boxes)
                            < _date_distance(bx_h, sob_cap_boxes)
                        )
                    )
                ):
                    continue
                if (
                    _SOB_CUE_RE.search(ln_h)
                    or _SOB_CUE_RE.search(prev_h)
                    or _date_distance(bx_h, sob_cap_boxes) < float("inf")
                ):
                    has_sob_cued = True
                    break
            if not has_sob_cued:
                failures.append(f"shippedOnBoardDate_cue_missing:{sob_raw}")

    # 5b. Port-role ownership check (POL vs POD swap detection on cover slots)
    route_obj = target.get("route")
    if isinstance(route_obj, Mapping):
        pol_obj = route_obj.get("portOfLoading")
        pod_obj = route_obj.get("portOfDischarge")
        pol_nm = str(pol_obj.get("name") or "").strip() if isinstance(pol_obj, Mapping) else ""
        pod_nm = str(pod_obj.get("name") or "").strip() if isinstance(pod_obj, Mapping) else ""
        pol_norm = _norm_alnum(pol_nm)
        pod_norm = _norm_alnum(pod_nm)
        if len(pol_norm) >= 3 and not _wrapped_witness(
            pol_norm, cover_non_legal_items, normalized_pages[0]
        ):
            failures.append("portOfLoading_missing_on_cover")
        if len(pod_norm) >= 3 and not _wrapped_witness(
            pod_norm, cover_non_legal_items, normalized_pages[0]
        ):
            failures.append("portOfDischarge_missing_on_cover")
        if (
            len(pol_norm) >= 3
            and len(pod_norm) >= 3
            and pol_norm != pod_norm
            and pol_norm not in pod_norm
            and pod_norm not in pol_norm
        ):

            def _is_port_caption(txt: str, cap_re: re.Pattern[str]) -> bool:
                s = txt.strip()
                if len(s) > 60 or not cap_re.search(s):
                    return False
                if _POL_CAPTION_RE.search(s) and _POD_CAPTION_RE.search(s):
                    return False
                # Exclude destination-agent headings (`AGENT AT PORT OF DISCHARGE`)
                return not bool(re.search(r"\bAGENT\b", s, re.IGNORECASE))

            pol_caps = [
                (txt, bx) for txt, bx in cover_items if _is_port_caption(txt, _POL_CAPTION_RE)
            ]
            pod_caps = [
                (txt, bx) for txt, bx in cover_items if _is_port_caption(txt, _POD_CAPTION_RE)
            ]

            pair = _paired_port_columns(
                pol_caps, pod_caps, cover_non_legal_items, pol_norm, pod_norm
            )
            if pair is not None:
                pol_slot, pod_slot = pair
            else:

                def _port_cap_dist(
                    cap_box: tuple[float, float, float, float],
                    val_box: tuple[float, float, float, float],
                ) -> float | None:
                    cx1, cy1, cx2, cy2 = cap_box
                    rx1, ry1, _rx2, ry2 = val_box
                    c_yc = 0.5 * (cy1 + cy2)
                    r_yc = 0.5 * (ry1 + ry2)
                    is_under = (
                        (cy2 - 0.004 <= ry1 <= cy2 + 0.055)
                        and (rx1 >= cx1 - 0.025)
                        and (rx1 <= cx2 + 0.03)
                    )
                    is_beside = abs(r_yc - c_yc) <= 0.012 and (cx2 - 0.005 <= rx1 <= cx2 + 0.14)
                    if is_under:
                        return abs(rx1 - cx1) * 1.4 + max(0.0, ry1 - cy2)
                    if is_beside:
                        return (rx1 - cx2) + abs(r_yc - c_yc) * 2.0
                    return None

                pol_chunks: list[str] = []
                pod_chunks: list[str] = []
                for txt, _bx in pol_caps:
                    m_cap = _POL_CAPTION_RE.search(txt)
                    if m_cap is not None and len(txt[m_cap.end() :].strip(" :.-/")) >= 3:
                        pol_chunks.append(txt[m_cap.end() :])
                for txt, _bx in pod_caps:
                    m_cap = _POD_CAPTION_RE.search(txt)
                    if m_cap is not None and len(txt[m_cap.end() :].strip(" :.-/")) >= 3:
                        pod_chunks.append(txt[m_cap.end() :])

                # Assign each value region strictly to its NEAREST owning port caption (POL vs POD)
                for r_txt, r_bx in cover_non_legal_items:
                    if _POL_CAPTION_RE.search(r_txt) or _POD_CAPTION_RE.search(r_txt):
                        continue
                    if _LEGAL_BOILERPLATE_RE.search(r_txt):
                        continue
                    d_pol = min(
                        (d for _, cbx in pol_caps if (d := _port_cap_dist(cbx, r_bx)) is not None),
                        default=None,
                    )
                    d_pod = min(
                        (d for _, cbx in pod_caps if (d := _port_cap_dist(cbx, r_bx)) is not None),
                        default=None,
                    )
                    if d_pol is not None and (d_pod is None or d_pol + 0.004 < d_pod):
                        pol_chunks.append(r_txt)
                    elif d_pod is not None and (d_pol is None or d_pod + 0.004 < d_pol):
                        pod_chunks.append(r_txt)

                pol_slot = _norm_alnum(" ".join(pol_chunks))
                pod_slot = _norm_alnum(" ".join(pod_chunks))
            if pol_slot and (pod_norm in pol_slot) and (pol_norm not in pol_slot):
                failures.append("port_role_swap:pol_slot_has_pod")
            if pod_slot and (pol_norm in pod_slot) and (pod_norm not in pod_slot):
                failures.append("port_role_swap:pod_slot_has_pol")

    # 6. Party-role ownership check (Shipper vs Consignee names, addresses & IDs) & Party ID audit
    pts = target.get("parties")
    if isinstance(pts, Mapping):
        shp_o = pts.get("shipper")
        cng_o = pts.get("consignee")
        shp_nm = str(shp_o.get("name") or "").strip() if isinstance(shp_o, Mapping) else ""
        cng_nm = str(cng_o.get("name") or "").strip() if isinstance(cng_o, Mapping) else ""
        shp_norm = _norm_alnum(shp_nm)
        cng_norm = _norm_alnum(cng_nm)

        def _party_slot_norm(cap_re: re.Pattern[str], other_re: re.Pattern[str]) -> str:
            # Party boxes ALWAYS reside in the upper half of cover (`y1 < 0.48`); pick the
            # single highest caption box so cargo-body headers never bleed into party slots!
            cap_boxes = [
                bx
                for txt, bx in cover_items
                if bx[1] < 0.48 and cap_re.search(txt.strip()) and not other_re.search(txt.strip())
            ]
            if not cap_boxes:
                return ""
            cx1, _cy1, cx2, cy2 = min(cap_boxes, key=lambda b: (b[1], b[0]))
            col_x_hi = max(cx2 + 0.08, cx1 + 0.38)
            other_tops = [
                bx[1]
                for txt, bx in cover_items
                if bx[1] > cy2 + 0.015
                and bx[0] >= cx1 - 0.04
                and bx[0] <= col_x_hi
                and (
                    other_re.search(txt.strip())
                    or re.match(
                        r"^(?:\d{1,2}\.\s*)?(?:SHIPPER|EXPORTER|CONSIGNEE|NOTIFY|1ST\s+NOTIFY|"
                        r"ALSO\s+NOTIFY|FORWARDING|DELIVERY|FOR\s+DELIVERY|DESTINATION\s+AGENT|"
                        r"AGENT\s+AT|PLEASE\s+APPLY|PORT|VESSEL|OCEAN\s+VESSEL|PLACE\s+OF|"
                        r"PRE-?CARRIAGE|MARKS|PARTICULARS|DESCRIPTION|CONTAINER)\b",
                        txt.strip(),
                        re.I,
                    )
                )
                and not cap_re.search(txt.strip())
            ]
            y_stop = min(other_tops, default=cy2 + 0.14)
            y_hi = min(cy2 + 0.14, y_stop - 0.002)
            chunks: list[str] = []
            for r_txt, (rx1, ry1, _rx2, _ry2) in cover_items:
                if cap_re.search(r_txt.strip()) or other_re.search(r_txt.strip()):
                    continue
                if (cy2 - 0.004 <= ry1 <= y_hi) and (rx1 >= cx1 - 0.03) and (rx1 <= col_x_hi):
                    chunks.append(r_txt)
            return _norm_alnum(" ".join(chunks))

        shp_slot = _party_slot_norm(_SHIPPER_CAPTION_RE, _CONSIGNEE_CAPTION_RE)
        cng_slot = _party_slot_norm(_CONSIGNEE_CAPTION_RE, _SHIPPER_CAPTION_RE)
        ntf_slot = _party_slot_norm(_NOTIFY_CAPTION_RE, _SHIPPER_CAPTION_RE)
        fwd_slot = _party_slot_norm(_FWD_CAPTION_RE, _SHIPPER_CAPTION_RE)
        dag_slot = _party_slot_norm(_DELIV_AGENT_CAPTION_RE, _SHIPPER_CAPTION_RE)

        # Cover Page 0 core party name presence check
        if len(shp_norm) >= 5 and shp_norm[: min(12, len(shp_norm))] not in cover_non_legal_alnum:
            failures.append("shipper_missing_on_cover")
        if (
            len(cng_norm) >= 5
            and not any(bw in cng_nm.upper() for bw in ("TO ORDER", "TO THE ORDER"))
            and cng_norm[: min(12, len(cng_norm))] not in cover_non_legal_alnum
        ):
            failures.append("consignee_missing_on_cover")

        # Extended cross-party name swap check across ALL 5 cover party boxes (`parties.md`)
        ntf0_o = (pts.get("notifyParties") or [None])[0]
        fwd_o = pts.get("forwardingAgent")
        dag_o = pts.get("deliveryAgent")
        party_slots_map = {
            "shipper": (shp_o, shp_slot),
            "consignee": (cng_o, cng_slot),
            "notify": (
                ntf0_o if isinstance(ntf0_o, Mapping) and not ntf0_o.get("sameAs") else None,
                ntf_slot,
            ),
            "forwardingAgent": (fwd_o, fwd_slot),
            "deliveryAgent": (dag_o, dag_slot),
        }
        party_keys_norm: dict[str, str] = {}
        for p_rk, (p_ob, _) in party_slots_map.items():
            if isinstance(p_ob, Mapping):
                p_nm_s = str(p_ob.get("name") or "").strip()
                p_n = _norm_alnum(p_nm_s)
                if len(p_n) >= 6:
                    party_keys_norm[p_rk] = p_n[: min(14, len(p_n))]
        for rk_a, (_, slot_a) in party_slots_map.items():
            key_a = party_keys_norm.get(rk_a, "")
            if not slot_a or not key_a:
                continue
            for rk_b, key_b in party_keys_norm.items():
                if rk_a == rk_b or key_a == key_b or key_a[:10] in key_b or key_b[:10] in key_a:
                    continue
                if key_b in slot_a and key_a not in slot_a:
                    failures.append(f"party_role_swap:{rk_a}_slot_has_{rk_b}")
                    break

        # 6b. Spatial owner-box check for Shipper vs Consignee address-only swaps!
        shp_addr = str(shp_o.get("addressLine") or "").strip() if isinstance(shp_o, Mapping) else ""
        cng_addr = str(cng_o.get("addressLine") or "").strip() if isinstance(cng_o, Mapping) else ""
        shp_addr_norm = _norm_alnum(shp_addr)
        cng_addr_norm = _norm_alnum(cng_addr)
        if (
            len(shp_addr_norm) >= 10
            and len(cng_addr_norm) >= 10
            and shp_addr_norm != cng_addr_norm
            and shp_addr_norm[:12] not in cng_addr_norm
            and cng_addr_norm[:12] not in shp_addr_norm
        ):
            shp_a_toks = [
                t for t in re.findall(r"[a-z0-9]{5,}", shp_addr.lower()) if t not in cng_addr_norm
            ]
            cng_a_toks = [
                t for t in re.findall(r"[a-z0-9]{5,}", cng_addr.lower()) if t not in shp_addr_norm
            ]
            if shp_a_toks and cng_a_toks:
                if shp_slot:
                    s_hits = sum(1 for t in shp_a_toks if t in shp_slot)
                    c_hits = sum(1 for t in cng_a_toks if t in shp_slot)
                    if c_hits >= max(2, len(cng_a_toks) // 2) and s_hits == 0:
                        failures.append("party_address_swap:shipper_slot_has_consignee_addr")
                if cng_slot:
                    s_hits = sum(1 for t in shp_a_toks if t in cng_slot)
                    c_hits = sum(1 for t in cng_a_toks if t in cng_slot)
                    if s_hits >= max(2, len(shp_a_toks) // 2) and c_hits == 0:
                        failures.append("party_address_swap:consignee_slot_has_shipper_addr")
        cng = pts.get("consignee")
        cng_is_bank_or_to = bool(
            cng is None
            or not isinstance(cng, Mapping)
            or not str(cng.get("name") or "").strip()
            or any(
                bw in str(cng.get("name") or "").upper()
                for bw in ("BANK", "TO ORDER", "TO THE ORDER")
            )
        )
        role_objs: list[tuple[str, Mapping[str, Any]]] = []
        for rk in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
            p_o = pts.get(rk)
            if isinstance(p_o, Mapping):
                role_objs.append((rk, p_o))
        for ni, np_o in enumerate(pts.get("notifyParties") or []):
            if isinstance(np_o, Mapping):
                role_objs.append((f"notifyParties[{ni}]", np_o))

        def _canon_owner(role_key: str) -> str:
            if role_key.startswith("notifyParties"):
                return "notify"
            if role_key in ("shipper", "consignee"):
                return role_key
            return "agent"

        owners_by_val: dict[str, set[str]] = {}
        for rk, p_o in role_objs:
            co = _canon_owner(rk)
            for pid in p_o.get("partyIdentifiers") or []:
                vn = _norm_alnum(str(pid.get("value") or "").strip())
                if vn:
                    owners_by_val.setdefault(vn, set()).add(co)

        non_legal_lines_no_acid = _strip_acid_numbers(non_legal_lines)
        # 6c. Party country witness (`94/94`) + phone/email/contact presence (`16/16`)
        for rk, p_o in role_objs:
            if p_o.get("sameAs"):
                continue
            c_str = str(p_o.get("country") or "").strip().upper()
            if c_str:
                slot = party_slots_map.get(
                    "notify" if rk.startswith("notifyParties") else rk, (None, "")
                )[1]
                if not any(
                    _local_country(c_str, p_o, slot, items, normalized)
                    for items, normalized in zip(evidence_pages, normalized_pages, strict=True)
                ):
                    failures.append(f"party_country_missing:{rk}:{c_str}")
            cd_o = p_o.get("contactDetails")
            if isinstance(cd_o, Mapping):
                for phi, ph_val in enumerate(cd_o.get("phoneNumbers") or []):
                    ph_digits = re.sub(r"\D+", "", str(ph_val or ""))
                    if len(ph_digits) >= 7 and ph_digits[-7:] not in re.sub(
                        r"\D+", "", non_legal_joined
                    ):
                        failures.append(f"party_phone_missing:{rk}[{phi}]")
                for ei, em_val in enumerate(cd_o.get("emailAddresses") or []):
                    em_n = _norm_alnum(str(em_val or ""))
                    if len(em_n) >= 6 and em_n not in non_legal_alnum:
                        failures.append(f"party_email_missing:{rk}[{ei}]")

        # 6d. Omitted party ID check (`124/124`): explicit `VAT`/`EORI`/`USCI`/`TRN`/`CRN`
        # inside a party box whose party has no matching `partyIdentifiers` entry!
        all_target_pid_norms = set(owners_by_val.keys())
        for slot_rk, cap_re_s, oth_re_s in (
            ("shipper", _SHIPPER_CAPTION_RE, _CONSIGNEE_CAPTION_RE),
            ("consignee", _CONSIGNEE_CAPTION_RE, _SHIPPER_CAPTION_RE),
            ("notify", _NOTIFY_CAPTION_RE, _SHIPPER_CAPTION_RE),
        ):
            cap_bs = [
                bx
                for txt, bx in cover_items
                if bx[1] < 0.48
                and cap_re_s.search(txt.strip())
                and not oth_re_s.search(txt.strip())
            ]
            if not cap_bs:
                continue
            cx1_s, _cy1_s, cx2_s, cy2_s = min(cap_bs, key=lambda b: (b[1], b[0]))
            col_hi_s = max(cx2_s + 0.08, cx1_s + 0.38)
            box_raw_lines = [
                r_txt
                for r_txt, (rx1, ry1, _rx2, _ry2) in cover_items
                if (cy2_s - 0.004 <= ry1 <= cy2_s + 0.13)
                and (rx1 >= cx1_s - 0.03)
                and (rx1 <= col_hi_s)
                and not cap_re_s.search(r_txt.strip())
            ]
            for bln in _strip_acid_numbers(box_raw_lines):
                for m_pid in _EXPLICIT_PID_VALUE_SCAN_RE.finditer(bln):
                    pid_cand = _norm_alnum(m_pid.group(1))
                    if (
                        len(pid_cand) >= 6
                        and sum(c.isdigit() for c in pid_cand) >= 3
                        and pid_cand not in all_target_pid_norms
                    ):
                        failures.append(f"omitted_party_id_printed:{slot_rk}:{m_pid.group(1)}")
                        break

        # Typed exporter/importer IDs are also disclosed in the shipment
        # declarations below the cargo, outside the cover party blocks.
        shipper_country = (
            str(shp_o.get("country") or "").upper() if isinstance(shp_o, Mapping) else ""
        )
        shipper_code = _COUNTRY_CODES.get(shipper_country)
        exporter_codes = set(_EXPORTER_COUNTRY_CODE.findall(non_legal_joined.upper()))
        country_conflict = bool(
            shipper_code and exporter_codes and shipper_code not in exporter_codes
        )
        for ln in non_legal_lines_no_acid:
            # R35 explicitly withholds foreign exporter IDs if the declaration
            # contradicts the shipper country. Independent block evidence still applies.
            if country_conflict and ln.upper().startswith(("FOREIGN EXPORTER", "EXPORTER")):
                continue
            if not re.match(
                r"^(?:SHIPPER|FOREIGN EXPORTER|EXPORTER|CONSIGNEE|IMPORTER|LOCAL IMPORTER)\b",
                ln,
                re.I,
            ):
                continue
            for match in _EXPLICIT_PID_VALUE_SCAN_RE.finditer(ln):
                candidate = _norm_alnum(match[1])
                if (
                    sum(ch.isdigit() for ch in candidate) >= 3
                    and candidate not in all_target_pid_norms
                ):
                    failures.append("omitted_party_id_printed:declaration")
                    break

        for rk, p_o in role_objs:
            for pi, pid in enumerate(p_o.get("partyIdentifiers") or []):
                val = str(pid.get("value") or "").strip()
                val_norm = _norm_alnum(val)
                if not val_norm:
                    continue
                # Prevent a short ID from matching interior digits.
                pid_tok_re = _token_bounded_id_pattern(val)
                matched_indices = [
                    li
                    for li, ln in enumerate(non_legal_lines_no_acid)
                    if (
                        pid_tok_re.search(ln)
                        if pid_tok_re is not None
                        else (val_norm in _norm_alnum(ln))
                    )
                ]
                if not matched_indices:
                    failures.append(f"party_id_missing:{rk}[{pi}]")
                    continue
                matched_lines = [non_legal_lines[li] for li in matched_indices]
                valid_owners = owners_by_val.get(val_norm, {_canon_owner(rk)})
                # Reject if ANY matched line attributes this ID to a role NOT in valid_owners!
                for m_ln in matched_lines:
                    up = m_ln.strip().upper()
                    if re.match(r"^(?:SHIPPER|EXPORTER|FOREIGN\s+EXPORTER)\b", up):
                        if "shipper" not in valid_owners:
                            failures.append(f"party_id_role_swap:{rk}[{pi}]:{up[:32]}")
                            break
                    elif re.match(r"^CONSIGNEE\b", up):
                        if "consignee" not in valid_owners:
                            failures.append(f"party_id_role_swap:{rk}[{pi}]:{up[:32]}")
                            break
                    elif re.match(r"^NOTIFY(?:\s+PARTY)?\b", up):
                        if "notify" not in valid_owners:
                            failures.append(f"party_id_role_swap:{rk}[{pi}]:{up[:32]}")
                            break
                    elif re.match(r"^(?:LOCAL\s+IMPORTER|EGYPTIAN\s+IMPORTER)\b", up):
                        importer_valid = ("consignee" in valid_owners) or (
                            "notify" in valid_owners and cng_is_bank_or_to
                        )
                        if not importer_valid:
                            failures.append(f"party_id_role_swap:{rk}[{pi}]:{up[:32]}")
                            break
                    elif (
                        re.match(r"^IMPORTER\b", up)
                        and ("consignee" not in valid_owners)
                        and ("notify" not in valid_owners)
                    ):
                        # In-box notify importer reg numbers are valid destination cues;
                        # shipper/exporter must NEVER carry an IMPORTER prefix!
                        failures.append(f"party_id_role_swap:{rk}[{pi}]:{up[:32]}")
                        break

                # Spatial owner-box binding check for ownerless in-box party IDs!
                slot_by_owner = {"shipper": shp_slot, "consignee": cng_slot, "notify": ntf_slot}
                for other_owner, other_slot in slot_by_owner.items():
                    if other_owner in valid_owners or not other_slot:
                        continue
                    if val_norm in other_slot:
                        own_in_own_slot = any(
                            val_norm in slot_by_owner.get(ow, "") for ow in valid_owners
                        )
                        if not own_in_own_slot:
                            failures.append(
                                f"party_id_box_swap:{rk}[{pi}]:found_in_{other_owner}_slot"
                            )
                            break

                # Within-party `identifierType` caption-compatibility check: if EVERY matched
                # occurrence carries an explicit unambiguous type caption and NONE matches
                # `pid["identifierType"]`, reject the type swap!
                exp_id_type = str(pid.get("identifierType") or "").strip()
                if exp_id_type:
                    line_inferred_sets: list[set[str]] = []
                    for li in matched_indices:
                        m_ln = non_legal_lines[li]
                        # Inspect strictly the caption prefix before `val` (plus preceding
                        # `REGISTRATION TYPE:` line for 2-line exporter declarations).
                        raw_pos = m_ln.upper().find(val[: min(5, len(val))].upper())
                        cap_prefix = m_ln[:raw_pos] if raw_pos >= 0 else m_ln
                        inferred = _infer_explicit_pid_types(cap_prefix)
                        # Check up to 4 preceding lines for 2-line `REGISTRATION TYPE:` headers
                        # ONLY when this line carries a generic/untyped header (never overriding an
                        # explicit incompatible same-line type caption!). Also inspect the next line
                        # when a long `REGISTRATION TYPE:` header wrapped onto two OCR lines.
                        if (not inferred) or _GENERIC_PID_HEADER_RE.search(cap_prefix):
                            for pj in range(li - 1, max(-1, li - 5), -1):
                                prev_ln = non_legal_lines[pj]
                                span_txt = (
                                    f"{prev_ln} {non_legal_lines[pj + 1]}"
                                    if (pj + 1 < li)
                                    else prev_ln
                                )
                                if "REGISTRATION TYPE" in span_txt.upper():
                                    prev_inf = _infer_explicit_pid_types(span_txt)
                                    if prev_inf:
                                        inferred = prev_inf
                                    break
                        line_inferred_sets.append(inferred)
                    if (
                        line_inferred_sets
                        and all(bool(s) for s in line_inferred_sets)
                        and not any(exp_id_type in s for s in line_inferred_sets)
                    ):
                        failures.append(
                            f"party_id_type_mismatch:{rk}[{pi}]:exp={exp_id_type}:got={sorted(line_inferred_sets[0])}"
                        )

    # 7. Finalized `PAGE k OF N` counter consistency (including wrapped `PAGE k` / `OF N` lines!)
    for p_idx, p_items in enumerate(pages_regions):
        exp_k = p_idx + 1
        p_texts_list = [t for t, _ in p_items]
        for li, txt in enumerate(p_texts_list):
            for m in _PAGE_COUNTER_RE.finditer(txt):
                got_k, got_n = int(m.group(1)), int(m.group(2))
                if got_k != exp_k or got_n != n_pages:
                    failures.append(
                        f"stale_page_counter:p{p_idx}:got={got_k}/{got_n}:exp={exp_k}/{n_pages}"
                    )
            # Also catch wrapped two-line `"PAGE 1"` followed by `"OF 2"` or `"PAGE"` + `"1 OF 2"`
            m1 = re.fullmatch(r"PAGE\s+(\d+)", txt.strip(), re.IGNORECASE)
            if m1 and li + 1 < len(p_texts_list):
                m2 = re.fullmatch(r"OF\s+(\d+)", p_texts_list[li + 1].strip(), re.IGNORECASE)
                if m2:
                    got_k, got_n = int(m1.group(1)), int(m2.group(1))
                    if got_k != exp_k or got_n != n_pages:
                        failures.append(
                            f"stale_page_counter_wrapped:p{p_idx}:got={got_k}/{got_n}:exp={exp_k}/{n_pages}"
                        )
            elif re.fullmatch(r"PAGE(?:\s+NO\.?)?", txt.strip(), re.IGNORECASE) and li + 1 < len(
                p_texts_list
            ):
                m_kn = re.fullmatch(
                    r"(\d+)\s*(?:OF|/)\s*(\d+)", p_texts_list[li + 1].strip(), re.IGNORECASE
                )
                if m_kn:
                    got_k, got_n = int(m_kn.group(1)), int(m_kn.group(2))
                    if got_k != exp_k or got_n != n_pages:
                        failures.append(
                            f"stale_page_counter_captioned:p{p_idx}:got={got_k}/{got_n}:exp={exp_k}/{n_pages}"
                        )

    return failures


__all__ = ["audit_r35_post_ocr_evidence"]
