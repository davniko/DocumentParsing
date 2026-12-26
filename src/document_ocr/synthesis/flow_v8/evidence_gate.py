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
from typing import Any

_ALNUM_RE = re.compile(r"[^a-z0-9]+")

_LEGAL_BOILERPLATE_RE = re.compile(
    r"(?:TERMS\s+AND\s+CONDITIONS\s+OF\s+CARRIAGE|CLAUSE\s+PARAMOUNT|"
    r"HAGUE[- ]VISBY|YORK[- ]ANTWERP|MULTIPLE\s+BILLS\s+OF\s+LADING|"
    r"PORT[- ]TO[- ]PORT\s+AND\s+MULTIMODAL\s+LIABILITY|"
    r"BOTH[- ]TO[- ]BLAME\s+COLLISION|HIMALAYA\s+PROTECTION|"
    r"GENERAL\s+AVERAGE\s+SHALL\s+BE\s+ADJUSTED|"
    r"RECEIVED\s+BY\s+THE\s+CARRIER\s+FROM\s+THE\s+SHIPPER\s+IN\s+APPARENT|"
    r"IN\s+WITNESS\s+WHEREOF|ONE\s+OF\s+WHICH\s+BEING\s+ACCOMPLISHED|"
    r"NUMBER\s+OF\s+ORIGINALS\s+SHOWN\s+ON\s+(?:THE\s+)?FACE|"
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
    r"NUMBER\s+OF\s+NEGOTIABLE\s+B/L\s+ISSUED|ORIGINAL\s+B/LS?|NO\.?\s*OF\s*ORIGINAL)\b",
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
            txt = str(
                getattr(reg, "text", None)
                or (reg.get("text", "") if isinstance(reg, Mapping) else "")
            ).strip()
            if not txt:
                continue
            raw_box = getattr(reg, "box", None)
            if raw_box is None and isinstance(reg, Mapping):
                raw_box = reg.get("box") or (0.0, 0.0, 0.0, 0.0)
            if hasattr(raw_box, "x1"):
                bx = (float(raw_box.x1), float(raw_box.y1), float(raw_box.x2), float(raw_box.y2))
            elif isinstance(raw_box, Sequence) and len(raw_box) == 4:
                bx = tuple(float(v) for v in raw_box)  # type: ignore[assignment]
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
    if re.search(r"CONTINUATION\s+SHEET|ATTACHED\s+RIDER|CONTAINER\s+SCHEDULE", joined, re.I):
        return False
    if re.search(r"TERMS\s+AND\s+CONDITIONS\s+OF\s+CARRIAGE", joined, re.IGNORECASE):
        return True
    legal_hits = len(_LEGAL_BOILERPLATE_RE.findall(joined))
    return legal_hits >= 6 and len(joined) >= 3500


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


_ORIG_RATIO_RE = re.compile(
    r"(?<![0-9A-Z])(?:([0-5]|ZERO|ONE|TWO|THREE|FOUR|FIVE)\s*(?:/|OF)\s*([0-5]|ZERO|ONE|TWO|THREE|FOUR|FIVE))(?![0-9A-Z])",
    re.IGNORECASE,
)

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


def _parse_orig_token(tok: str) -> int | None:
    up = tok.strip().upper()
    if up in _WORD_TO_NUM:
        return _WORD_TO_NUM[up]
    if up.isdigit():
        val = int(up)
        return val if 0 <= val <= 5 else None
    return None


def _extract_originals_totals(text: str) -> list[int]:
    """Extract declared originals totals, parsing `k OF N` / `k/N` ratios BEFORE standalone digits.

    Prevents ordinal `1` in `"1 OF 3"` or `"1/3"` from falsely witnessing `numberOfOriginals=1`.
    """
    totals: list[int] = []

    def _consume_ratio(m: re.Match[str]) -> str:
        denom = _parse_orig_token(m.group(2))
        if denom is not None:
            totals.append(denom)
        return " "

    remainder = _ORIG_RATIO_RE.sub(_consume_ratio, text)
    for d in re.findall(r"(?<![0-9])0?([0-5])(?![0-9])", remainder):
        totals.append(int(d))
    for w in re.findall(r"\b(ZERO|ONE|TWO|THREE|FOUR|FIVE)\b", remainder, re.IGNORECASE):
        totals.append(_WORD_TO_NUM[w.upper()])
    return totals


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
    r"(?:\s*\([^)]{1,30}\))?\s*:?$",
    re.IGNORECASE,
)
_CONSIGNEE_CAPTION_RE = re.compile(
    r"^(?:\d{1,2}\.\s*)?CONSIGNEE(?:\s*\([^)]{1,35}\))?\s*:?$",
    re.IGNORECASE,
)
_NOTIFY_CAPTION_RE = re.compile(
    r"^(?:\d{1,2}\.\s*)?(?:1ST\s+|FIRST\s+|ALSO\s+)?NOTIFY(?:\s+PARTY|\s+ADDRESS)?"
    r"(?:\s*\([^)]{1,30}\))?\s*:?$",
    re.IGNORECASE,
)
_POL_CAPTION_RE = re.compile(
    r"\b(?:PORT\s+OF\s+LOADING|LOADING\s+PORT)\b",
    re.IGNORECASE,
)
_POD_CAPTION_RE = re.compile(
    r"\b(?:PORT\s+OF\s+DISCHARGE|DISCHARGE\s+PORT)\b",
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
    r"\b(?:BKG|BOOK\.?\s*NO|BK\.?\s*NO|BKG\.?\s*NO)\b)",
    re.IGNORECASE,
)
_BL_NO_CAPTION_RE = re.compile(
    r"\b(?:B/L\s*(?:NO|NUM|NUMBER|#)\.?|BILL\s+OF\s+LADING\s*(?:NO|NUM|NUMBER|#)\.?|"
    r"WAYBILL\s*(?:NO|NUM|NUMBER|#)\.?|DOCUMENT\s*(?:NO|NUM|NUMBER|#)\.?|"
    r"M?B/L\s*#|B/L\s*REF\.?)\b",
    re.IGNORECASE,
)
_SCAC_CUE_RE = re.compile(
    r"\b(?:SCAC(?:\s*CODE)?|CARRIER\s*CODE|CARRIER\s*SCAC)\b",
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
    for view in (us_clean, eu_clean):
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


def _check_originals_witness(
    n_orig: int,
    cover_items: Sequence[tuple[str, tuple[float, float, float, float]]],
    non_legal_lines: Sequence[str],
) -> str | None:
    """Verify `numberOfOriginals` has an explicit non-contradictory witness in OCR."""
    word = _NUM_WORDS.get(n_orig, str(n_orig))
    # 1. Check regions near an explicit originals caption on cover (or inline in non-legal lines)
    caption_boxes = [bx for txt, bx in cover_items if _ORIG_CAPTION_RE.search(txt)]
    found_witness = False

    for line in non_legal_lines:
        if declared := _ORIG_BRACKET_RE.fullmatch(line):
            if int(declared[1]) != n_orig:
                return f"numberOfOriginals_contradiction:expected={n_orig}:line={line[:48]}"
            found_witness = True

    # Same-line originals declaration (e.g., "NO. OF ORIGINAL B/LS: THREE (3)" or "ORIGINALS: 1/3")
    for line in non_legal_lines:
        if not _ORIG_CAPTION_RE.search(line):
            continue
        m = _ORIG_CAPTION_RE.search(line)
        tail = line[m.end() :] if m else line
        totals = _extract_originals_totals(tail)
        if not totals:
            continue
        if n_orig in totals:
            found_witness = True
            break
        return f"numberOfOriginals_contradiction:expected={n_orig}:line={line[:48]}"

    # Spatial proximity directly below (first) or beside `NUMBER OF ORIGINALS` caption on cover,
    # never stealing a value that sits directly underneath a neighboring `PAGE` caption!
    contradiction_candidate: str | None = None
    _orig_val_shape_re = re.compile(
        r"^(?:ZERO|ONE|TWO|THREE|FOUR|FIVE|\d{1,2}|OF|/|[\(\)\s\-])+$", re.IGNORECASE
    )
    page_cap_boxes = [
        bx
        for txt, bx in cover_items
        if re.fullmatch(r"PAGE(?:\s+NO\.?)?", txt.strip(), re.IGNORECASE)
    ]

    def _is_under_page_cap(rx1: float, ry1: float, rx2: float) -> bool:
        rcx_l = 0.5 * (rx1 + rx2)
        return any(
            (rx1 >= px1 - 0.015)
            and (rcx_l <= px2 + 0.02)
            and (ry1 >= py2 - 0.006)
            and (ry1 <= py2 + 0.05)
            for px1, _py1, px2, py2 in page_cap_boxes
        )

    if not found_witness and caption_boxes:
        for check_mode in ("under", "beside"):
            for cx1, cy1, cx2, cy2 in caption_boxes:
                for txt, (rx1, ry1, rx2, _ry2) in cover_items:
                    if _ORIG_CAPTION_RE.search(txt) or _is_under_page_cap(rx1, ry1, rx2):
                        continue
                    rcx = 0.5 * (rx1 + rx2)
                    matched_pos = (
                        (
                            (rx1 >= cx1 - 0.015)
                            and (rcx <= cx2 + 0.04)
                            and (ry1 >= cy2 - 0.006)
                            and (ry1 <= cy2 + 0.085)
                        )
                        if check_mode == "under"
                        else (
                            (rx1 >= cx2 - 0.008) and (rx1 <= cx2 + 0.10) and abs(ry1 - cy1) <= 0.015
                        )
                    )
                    if not matched_pos or len(txt) > 26:
                        continue
                    totals = _extract_originals_totals(txt)
                    if not totals:
                        continue
                    if n_orig in totals:
                        found_witness = True
                        break
                    if _orig_val_shape_re.match(txt.strip()):
                        contradiction_candidate = (
                            f"numberOfOriginals_contradiction:expected={n_orig}:cell={txt[:32]}"
                        )
                if found_witness or contradiction_candidate is not None:
                    break
            if found_witness or contradiction_candidate is not None:
                break

    if not found_witness and contradiction_candidate is not None:
        return contradiction_candidate

    # 2. Fallback: unambiguous standalone originals format anywhere in non-legal text
    #    (e.g. `THREE (3)`, `3 (THREE)`, `1 OF THREE`, `ZERO (0)`, `1/3`)
    if not found_witness:
        if n_orig == 0:
            unambig_re = re.compile(
                r"\b(?:ZERO\s*\(\s*0\s*\)|0\s*\(\s*ZERO\s*\)|0\s*/\s*0)\b", re.IGNORECASE
            )
        else:
            unambig_re = re.compile(
                rf"(?:\b{word}\s*\(\s*{n_orig}\s*\)|\b{n_orig}\s*\(\s*{word}\s*\)|"
                rf"\b[1-{n_orig}]\s*(?:/|OF)\s*{word}\b|\b[1-{n_orig}]\s*/\s*{n_orig}\b)",
                re.IGNORECASE,
            )
        if any(unambig_re.search(ln) for ln in non_legal_lines):
            found_witness = True

    if not found_witness:
        return f"numberOfOriginals_unwitnessed:expected={n_orig}"
    return None


def audit_r35_post_ocr_evidence(
    target: Mapping[str, Any],
    pages_obj: Any,
) -> list[str]:
    """Audit post-OCR evidence integrity for an R35 document; returns list of failure codes."""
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
    for p_idx, p_items in enumerate(pages_regions):
        page_texts.append("\n".join(t for t, _ in p_items))
        if p_idx > 0 and _is_legal_page(p_items):
            continue
        for txt, bx in p_items:
            if _LEGAL_BOILERPLATE_RE.search(txt):
                continue
            non_legal_lines.append(txt)
            non_legal_items.append((txt, bx))

    non_legal_joined = "\n".join(non_legal_lines)
    cover_non_legal_lines = [t for t, _ in cover_items if not _LEGAL_BOILERPLATE_RE.search(t)]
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
    if target.get("numberOfOriginals") is not None:
        orig_err = _check_originals_witness(
            int(target["numberOfOriginals"]), cover_items, non_legal_lines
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
            for p_idx_m, p_items_m in enumerate(pages_regions):
                if p_idx_m > 0 and _is_legal_page(p_items_m):
                    continue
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
    if len(ctrs_list) >= 1:
        for p_idx, p_items in enumerate(pages_regions):
            if p_idx > 0 and _is_legal_page(p_items):
                continue
            hits: list[tuple[float, float, str]] = []
            for txt, (_x1, y1, _x2, y2) in p_items:
                tn = _norm_alnum(txt)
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
                y_hi = (
                    next_hit[0] - max(0.45 * next_hit[1], 0.005)
                    if next_hit is not None
                    else min(1.0, yc + max(10.0 * bh, 0.085))
                )
                y_hi_tight = y_hi if next_hit is not None else min(1.0, yc + max(4.0 * bh, 0.042))
                band_str = "\n".join(
                    t for t, (_rx1, ry1, _rx2, ry2) in p_items if y_lo <= 0.5 * (ry1 + ry2) <= y_hi
                )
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

    # 5a. B/L number, Booking number cue & B/L <-> Booking swap check, plus SCAC witness (§17.4)
    bl_raw = str(target.get("billOfLadingNumber") or "").strip()
    bk_raw = str(target.get("bookingNumber") or "").strip()
    bl_norm = _norm_alnum(bl_raw)
    bk_norm = _norm_alnum(bk_raw)
    if bl_norm and bl_norm not in non_legal_alnum:
        failures.append("bl_number_missing")
    if bk_norm:
        if bk_norm not in non_legal_alnum:
            failures.append("booking_number_missing")
        if not _BOOKING_CUE_RE.search(non_legal_joined):
            failures.append("booking_cue_missing")
        if (
            len(bl_norm) >= 4
            and len(bk_norm) >= 4
            and bl_norm != bk_norm
            and bl_norm not in bk_norm
            and bk_norm not in bl_norm
        ):

            def _is_id_caption(
                txt: str, cap_re: re.Pattern[str], other_re: re.Pattern[str]
            ) -> bool:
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
                    (cy2 - 0.004 <= ry1 <= cy2 + 0.055)
                    and (rx1 >= cx1 - 0.03)
                    and (rx1 <= cx2 + 0.04)
                )
                is_beside = abs(r_yc - c_yc) <= 0.015 and (cx2 - 0.006 <= rx1 <= cx2 + 0.16)
                if is_under:
                    return abs(rx1 - cx1) * 1.4 + max(0.0, ry1 - cy2)
                if is_beside:
                    return (rx1 - cx2) + abs(r_yc - c_yc) * 2.0
                return None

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
                    if m_k is not None and len(_norm_alnum(ln[m_k.end() :])) >= 4:
                        bk_chunks.append(ln[m_k.end() :])

            for r_txt, r_bx in cover_items:
                if _BL_NO_CAPTION_RE.search(r_txt) or _BOOKING_CUE_RE.search(r_txt):
                    continue
                if _LEGAL_BOILERPLATE_RE.search(r_txt):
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
            if bl_slot and (bk_norm in bl_slot) and (bl_norm not in bl_slot):
                failures.append("bl_booking_swap:bl_slot_has_booking")
            if bk_slot and (bl_norm in bk_slot) and (bk_norm not in bk_slot):
                failures.append("bl_booking_swap:booking_slot_has_bl")

    tr_obj = target.get("transport")
    if isinstance(tr_obj, Mapping):
        scac_val = str(tr_obj.get("carrierCode") or "").strip().upper()
        if len(scac_val) == 4 and scac_val.isalpha():
            stripped_for_scac = non_legal_joined
            for raw_excl in (
                bl_raw,
                bk_raw,
                *(str(c.get("equipmentIdentifier") or "").strip() for c in ctrs_list),
            ):
                excl_re = _flexible_id_pattern(raw_excl)
                if excl_re is not None:
                    stripped_for_scac = excl_re.sub(" ", stripped_for_scac)
            scac_tok_re = re.compile(rf"(?<![A-Z0-9]){re.escape(scac_val)}(?![A-Z0-9])", re.I)
            has_standalone_scac = bool(scac_tok_re.search(stripped_for_scac))
            has_cued_scac = False
            if not has_standalone_scac:
                for li, ln in enumerate(non_legal_lines):
                    if _SCAC_CUE_RE.search(ln):
                        win = (
                            f"{ln} {non_legal_lines[li + 1]}"
                            if li + 1 < len(non_legal_lines)
                            else ln
                        )
                        if scac_tok_re.search(win):
                            has_cued_scac = True
                            break
            if not has_standalone_scac and not has_cued_scac:
                failures.append(f"carrier_scac_unwitnessed:{scac_val}")

    # 5b. Port-role ownership check (POL vs POD swap detection on cover slots)
    route_obj = target.get("route")
    if isinstance(route_obj, Mapping):
        pol_obj = route_obj.get("portOfLoading")
        pod_obj = route_obj.get("portOfDischarge")
        pol_nm = str(pol_obj.get("name") or "").strip() if isinstance(pol_obj, Mapping) else ""
        pod_nm = str(pod_obj.get("name") or "").strip() if isinstance(pod_obj, Mapping) else ""
        pol_norm = _norm_alnum(pol_nm)
        pod_norm = _norm_alnum(pod_nm)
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
            for r_txt, r_bx in cover_items:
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
                if bx[1] < 0.48
                and cap_re.search(txt.strip())
                and len(txt.strip()) <= 45
                and not other_re.search(txt.strip())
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
                and len(txt.strip()) <= 60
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

        if (
            len(shp_norm) >= 6
            and len(cng_norm) >= 6
            and shp_norm != cng_norm
            and shp_norm[:10] not in cng_norm
            and cng_norm[:10] not in shp_norm
        ):
            shp_key = shp_norm[: min(14, len(shp_norm))]
            cng_key = cng_norm[: min(14, len(cng_norm))]
            if shp_slot and (cng_key in shp_slot) and (shp_key not in shp_slot):
                failures.append("party_role_swap:shipper_slot_has_consignee")
            if cng_slot and (shp_key in cng_slot) and (cng_key not in cng_slot):
                failures.append("party_role_swap:consignee_slot_has_shipper")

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
        for rk, p_o in role_objs:
            for pi, pid in enumerate(p_o.get("partyIdentifiers") or []):
                val = str(pid.get("value") or "").strip()
                val_norm = _norm_alnum(val)
                if not val_norm:
                    continue
                matched_indices = [
                    li
                    for li, ln in enumerate(non_legal_lines_no_acid)
                    if val_norm in _norm_alnum(ln)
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
