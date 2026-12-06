"""Coherent synthesis & validation helpers for the three R34 target extension fields.

Provides pure, deterministic, dependency-aware synthesis and consistency checks for:
  1. `bookingNumber` — format-preserving synthetic booking identifier generation (mirrors
     `billOfLadingNumber` whenever the source template shares one value across both boxes, or
     samples an independent format-preserving code otherwise).
  2. `numberOfOriginals` — negotiability- and waybill-consistent original-bill count sampling and
     source-format-preserving surface rendering (`THREE (3)`, `3 (THREE)`, `ZERO (0)`, `1 Of THREE`,
     `3`, `03`, etc.).
  3. `serviceMode` — equipment- and route-consistent semantic `loadMode` + paired
     `(originHandover, destinationHandover)` synthesis, surface rendering, and fail-closed
     cross-field consistency guards.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from document_ocr.label_schemas.bill_of_lading_r34 import (
    DestinationHandoverCategory,
    LoadModeCategory,
    OriginHandoverCategory,
    ServiceModeV7,
)
from document_ocr.synthesis.generators import (
    DeterministicStream,
    generate_from_surface_pattern,
    surface_pattern,
)

_COUNT_WORDS_UPPER: dict[int, str] = {
    0: "ZERO",
    1: "ONE",
    2: "TWO",
    3: "THREE",
    4: "FOUR",
    5: "FIVE",
    6: "SIX",
    7: "SEVEN",
    8: "EIGHT",
    9: "NINE",
}

_ORIGIN_HANDOVER_SHORT: dict[OriginHandoverCategory, str] = {
    "CONTAINER_YARD": "CY",
    "CONTAINER_FREIGHT_STATION": "CFS",
    "DOOR": "DOOR",
    "PORT": "PORT",
    "PIER": "PIER",
    "RAIL_RAMP": "RAMP",
    "FREE_IN": "FI",
}

_DEST_HANDOVER_SHORT: dict[DestinationHandoverCategory, str] = {
    "CONTAINER_YARD": "CY",
    "CONTAINER_FREIGHT_STATION": "CFS",
    "DOOR": "DOOR",
    "PORT": "PORT",
    "PIER": "PIER",
    "RAIL_RAMP": "RAMP",
    "FREE_OUT": "FO",
}

_LOAD_MODE_SHORT: dict[LoadModeCategory, str] = {
    "FULL_CONTAINER_LOAD": "FCL/FCL",
    "LESS_THAN_CONTAINER_LOAD": "LCL/LCL",
    "FCL_TO_LCL": "FCL/LCL",
    "LCL_TO_FCL": "LCL/FCL",
    "BREAKBULK": "BREAKBULK",
}

_SEA_WAYBILL_TITLE_RE = re.compile(
    r"(?:^|\n)\s*(?:NON[- ]NEGOTIABLE\s+)?(?:SEA\s*WAYBILL|EXPRESS\s+RELEASE\s+WAYBILL)\b",
    re.I,
)
_ALNUM_RE = re.compile(r"[^a-z0-9]+")

_LOAD_MODE_EVIDENCE_RE: dict[str, re.Pattern[str]] = {
    "FULL_CONTAINER_LOAD": re.compile(
        r"\b(?:fcl|fclfcl|fcl\s*[/\-]\s*fcl|full\s+container(?:\s+load)?)\b", re.I
    ),
    "LESS_THAN_CONTAINER_LOAD": re.compile(
        r"\b(?:lcl|lcllcl|lcl\s*[/\-]\s*lcl|less\s+than\s+container(?:\s+load)?)\b", re.I
    ),
    "FCL_TO_LCL": re.compile(r"\b(?:fcl\s*[/\-]\s*lcl|fcllcl|fcl\s+to\s+lcl)\b", re.I),
    "LCL_TO_FCL": re.compile(r"\b(?:lcl\s*[/\-]\s*fcl|lclfcl|lcl\s+to\s+fcl)\b", re.I),
    "BREAKBULK": re.compile(
        r"\b(?:break\s*bulk|b\s*/\s*b|conventional|ro[\s\-]*ro|non[\s\-]*container|bulk)\b", re.I
    ),
}

_ANY_EXPLICIT_LOAD_MODE_RE = re.compile(
    r"\b(?:fcl|lcl|fclfcl|lcllcl|fcllcl|lclfcl|full\s+container|less\s+than\s+container|"
    r"break\s*bulk)\b",
    re.I,
)

_HANDOVER_TOKEN_RE: dict[str, re.Pattern[str]] = {
    "CONTAINER_YARD": re.compile(
        r"\b(?:cy|c\.y\.|cycy|cyfo|cycfs|cydoor|doorcy|sdcy|cysd|cfscy|container\s+yard|yard)\b",
        re.I,
    ),
    "CONTAINER_FREIGHT_STATION": re.compile(
        r"\b(?:cfs|c\.f\.s\.|cfscfs|cfscy|cycfs|cfsfo|freight\s+station)\b", re.I
    ),
    "DOOR": re.compile(
        r"\b(?:door|dr|sd|house|hse|store\s+door|doordoor|doorcy|cydoor|sdcy|cysd|househouse)\b",
        re.I,
    ),
    "PORT": re.compile(r"\b(?:port|prt|tackle|portport)\b", re.I),
    "PIER": re.compile(r"\b(?:pier|berth|wharf|dock|pierpier)\b", re.I),
    "RAIL_RAMP": re.compile(r"\b(?:ramp|rail)\b", re.I),
    "FREE_IN": re.compile(r"\b(?:fi|fio|fios|fiost|fifo|free\s+in)\b", re.I),
    "FREE_OUT": re.compile(r"\b(?:fo|fio|fios|fiost|fifo|cyfo|cfsfo|free\s+out|liner\s+out)\b", re.I),
}

# Explicit non-boilerplate handover pair patterns (excludes "PORT TO PORT" title boilerplate).
_ANY_EXPLICIT_HANDOVER_PAIR_RE = re.compile(
    r"\b(?:cy|cfs|door|sd|house|pier|ramp|fi)\s*(?:[/\-]|\s+to\s+)\s*"
    r"(?:cy|cfs|door|sd|house|pier|ramp|fo)\b|"
    r"\b(?:cycy|cfscfs|cyfo|fifo|doordoor|doorcy|cydoor|sdcy|cysd|pierpier)\b",
    re.I,
)

_ORIG_COUNT_TOKENS: dict[int, str] = {
    0: r"(?:0|00|zero|nil|none)",
    1: r"(?:1|01|one)",
    2: r"(?:2|02|two)",
    3: r"(?:3|03|three)",
    4: r"(?:4|04|four)",
    5: r"(?:5|05|five)",
    6: r"(?:6|06|six)",
    7: r"(?:7|07|seven)",
    8: r"(?:8|08|eight)",
    9: r"(?:9|09|nine)",
}

_ORIG_CUE_RE = re.compile(
    r"(?:no\.?\s*of\s*orig|number\s*(?:(?:&|and)\s*sequence\s*)?of\s*orig|"
    r"orig(?:inal)?s?\s*(?:b(?:\(s\))?/?l|bill|issued|signed)?|witness\s+whereof|set\s+of)",
    re.I,
)

_EXPLICIT_ORIG_CAPTION_VAL_RE = re.compile(
    r"(?:no\.?\s*of\s*orig|number\s*(?:(?:&|and)\s*sequence\s*)?of\s*orig)"
    r"[^\n]{0,40}(?:\n[^\n]{0,20})?\b(?:three|two|one|zero|3|2|1|0)\b",
    re.I,
)

_FREIGHT_ARRANGEMENT_RE: dict[str, re.Pattern[str]] = {
    "prepaid": re.compile(r"\b(?:prepaid|pre[\-\s]*paid|ppd|freight\s+paid)\b", re.I),
    "collect": re.compile(r"\b(?:collect|col|to\s+collect|payable\s+at\s+dest)\b", re.I),
    "payable_elsewhere": re.compile(r"\b(?:elsewhere|as\s+arranged|third\s+party)\b", re.I),
    "prepaid_and_collect": re.compile(
        r"(?:prepaid|ppd).*(?:collect)|(?:collect).*(?:prepaid|ppd)", re.I | re.S
    ),
}


def has_load_mode_evidence(text: str, load_mode: str) -> bool:
    """Return True if `text` carries explicit OCR evidence for `load_mode`."""
    pat = _LOAD_MODE_EVIDENCE_RE.get(load_mode)
    return bool(pat.search(text)) if pat is not None else False


def has_handover_evidence(text: str, origin: str, destination: str) -> bool:
    """Return True if `text` carries explicit OCR evidence for both handover endpoints."""
    p_orig = _HANDOVER_TOKEN_RE.get(origin)
    p_dest = _HANDOVER_TOKEN_RE.get(destination)
    if p_orig is None or p_dest is None:
        return False
    return bool(p_orig.search(text) and p_dest.search(text))


def has_originals_evidence(text: str, count: int) -> bool:
    """Return True if `text` carries context-grounded evidence for `numberOfOriginals=count`."""
    if count == 0 and re.search(
        r"\b(?:sea\s*waybill|waybill|express\s+release|telex\s+release|surrendered?|"
        r"non[\s\-]*negotiable\s+waybill|zero\s*[\(/]\s*0\s*\)?|0\s*[\(/]\s*zero\s*\)?)\b",
        text,
        re.I,
    ):
        return True
    tok = _ORIG_COUNT_TOKENS.get(count, re.escape(str(count)))
    word = _COUNT_WORDS_UPPER.get(count)
    if word is not None:
        w = word.lower()
        if re.search(
            rf"\b(?:{w}\s*[\(/]\s*0?{count}\s*\)?|0?{count}\s*[\(/]\s*{w}\s*\)?)\b",
            text,
            re.I,
        ):
            return True
    for match in _ORIG_CUE_RE.finditer(text):
        window = text[max(0, match.start() - 60) : min(len(text), match.end() + 180)]
        if re.search(rf"\b{tok}\b", window, re.I):
            return True
    return False


def reconcile_surviving_service_mode(
    donors: Sequence[tuple[Mapping[str, Any] | None, str, str]],
) -> tuple[bool, dict[str, str] | None]:
    """Reconcile `serviceMode` strictly from surviving donor regions, failing closed on leaks.

    Each entry in `donors` is `(donor_service_mode, kept_text, full_text)`.
    A donor's `loadMode` or `(originHandover, destinationHandover)` is only carried into the
    realized target when its explicit OCR evidence survived inside `kept_text`. Discarded zones
    never import phantom labels, partial split leaks on dropped donors fail closed, and
    cross-donor conflicts reject fail-closed.
    """
    surviving_lms: set[str] = set()
    surviving_hos: set[tuple[str, str]] = set()
    dropped_lm_kept_blobs: list[str] = []
    dropped_ho_kept_blobs: list[str] = []

    for svc, kept_text, full_text in donors:
        if not isinstance(svc, Mapping):
            continue
        lm = svc.get("loadMode")
        if lm is not None:
            lm_str = str(lm)
            if has_load_mode_evidence(kept_text, lm_str):
                surviving_lms.add(lm_str)
            elif has_load_mode_evidence(full_text, lm_str):
                # Evidence resided in this donor's discarded zone -> do not import.
                dropped_lm_kept_blobs.append(kept_text)
            else:
                # Implicit/non-standard source evidence: zone ownership cannot be proven safely.
                return False, None

        oh = svc.get("originHandover")
        dh = svc.get("destinationHandover")
        if (oh is None) != (dh is None):
            return False, None
        if oh is not None and dh is not None:
            oh_str, dh_str = str(oh), str(dh)
            if has_handover_evidence(kept_text, oh_str, dh_str):
                surviving_hos.add((oh_str, dh_str))
            elif has_handover_evidence(full_text, oh_str, dh_str):
                dropped_ho_kept_blobs.append(kept_text)
            else:
                return False, None

    if len(surviving_lms) > 1 or len(surviving_hos) > 1:
        return False, None

    merged: dict[str, str] = {}
    if surviving_lms:
        merged["loadMode"] = next(iter(surviving_lms))
    if surviving_hos:
        oh_val, dh_val = next(iter(surviving_hos))
        merged["originHandover"] = oh_val
        merged["destinationHandover"] = dh_val

    if "loadMode" not in merged and any(
        _ANY_EXPLICIT_LOAD_MODE_RE.search(blob) for blob in dropped_lm_kept_blobs
    ):
        return False, None
    if "originHandover" not in merged and any(
        _ANY_EXPLICIT_HANDOVER_PAIR_RE.search(blob) for blob in dropped_ho_kept_blobs
    ):
        return False, None

    return True, (merged or None)


def reconcile_surviving_number_of_originals(
    donors: Sequence[tuple[int | None, str, str]],
    *,
    negotiability: str | None,
    header_text: str,
) -> tuple[bool, int | None]:
    """Reconcile `numberOfOriginals` strictly from surviving donor regions, failing closed."""
    surviving: set[int] = set()
    dropped_kept_blobs: list[str] = []

    for orig_val, kept_text, full_text in donors:
        if not isinstance(orig_val, int) or isinstance(orig_val, bool):
            continue
        if has_originals_evidence(kept_text, orig_val):
            surviving.add(orig_val)
        elif has_originals_evidence(full_text, orig_val):
            # Donor printed its original-bill count in a discarded zone -> do not import.
            dropped_kept_blobs.append(kept_text)
        else:
            return False, None

    if len(surviving) > 1:
        return False, None
    resolved = next(iter(surviving), None)
    if resolved is not None:
        if negotiability == "negotiable" and resolved == 0:
            return False, None
        if resolved > 0 and _SEA_WAYBILL_TITLE_RE.search(header_text[:800]):
            return False, None
    elif any(_EXPLICIT_ORIG_CAPTION_VAL_RE.search(blob) for blob in dropped_kept_blobs):
        return False, None
    return True, resolved


def freight_arrangement_survived(
    freight: Mapping[str, Any] | None,
    *,
    kept_text: str,
    full_text: str,
) -> bool:
    """Return False if `freight.paymentArrangement` evidence lived only in a discarded zone."""
    if not isinstance(freight, Mapping):
        return True
    pa = freight.get("paymentArrangement")
    if not isinstance(pa, str) or not pa.strip():
        return True
    pat = _FREIGHT_ARRANGEMENT_RE.get(pa.lower())
    if pat is None:
        return True
    if pat.search(kept_text):
        return True
    return not pat.search(full_text)


def merge_service_modes(
    *modes: Mapping[str, Any] | None,
) -> tuple[bool, dict[str, str] | None]:
    """Merge `serviceMode` dicts across layout donors, failing closed on any conflict."""
    merged: dict[str, str] = {}
    for raw in modes:
        if not isinstance(raw, Mapping):
            continue
        for key in ("loadMode", "originHandover", "destinationHandover"):
            val = raw.get(key)
            if val is None:
                continue
            val_str = str(val)
            existing = merged.get(key)
            if existing is not None and existing != val_str:
                return False, None
            merged[key] = val_str
    if ("originHandover" in merged) != ("destinationHandover" in merged):
        return False, None
    return True, (merged or None)


def _norm_alnum(text: str) -> str:
    return _ALNUM_RE.sub("", text.lower())


def generate_synthetic_booking_number(
    source_booking: str,
    *,
    bill_of_lading_number: str | None,
    source_bill_of_lading_number: str | None,
    stream: DeterministicStream,
) -> str:
    """Generate a format-preserving fictional booking number coupled to B/L equality.

    If the source template prints the exact same identifier under both Booking No. and B/L No.
    (standard on Maersk/MSC/Hapag templates), reuse the descendant's newly generated
    `bill_of_lading_number`. Otherwise generate a distinct deterministic code matching
    `source_booking`'s exact character-class and separator pattern.
    """
    cleaned = source_booking.strip()
    if not cleaned:
        raise ValueError("source_booking must be a non-empty string")

    if (
        bill_of_lading_number
        and source_bill_of_lading_number
        and _norm_alnum(cleaned) == _norm_alnum(source_bill_of_lading_number)
    ):
        return bill_of_lading_number

    excluded = {cleaned}
    if source_bill_of_lading_number:
        excluded.add(source_bill_of_lading_number)
    return generate_from_surface_pattern(
        pattern=surface_pattern(cleaned),
        stream=stream.derive("r34:booking_number"),
        excluded=excluded,
    )


def sample_consistent_number_of_originals(
    source_count: int | None,
    *,
    negotiability: str | None,
    is_sea_waybill: bool,
    stream: DeterministicStream,
    vary: bool = True,
) -> int | None:
    """Sample or preserve `numberOfOriginals` respecting negotiability and waybill constraints.

    Domain dependencies enforced:
      - `is_sea_waybill=True` (explicit Sea Waybill / Express Release) -> always `0`.
      - `negotiability == "negotiable"` (`TO ORDER` B/L) -> strictly `>= 1` (never `0`).
      - `negotiability == "non_negotiable"` (straight B/L) -> preserves zero vs. positive issuance
        regime; when varying positive counts, samples realistically from `{3, 1, 2}` (70/22/8%).
    """
    if source_count is None:
        return None
    if source_count < 0 or source_count > 99:
        raise ValueError(f"source_count out of range [0, 99]: {source_count}")

    if is_sea_waybill:
        return 0
    if negotiability == "negotiable":
        if not vary and source_count >= 1:
            return source_count
        draw = stream.derive("r34:orig_count_neg").randbelow(100)
        if draw < 70:
            return 3
        if draw < 92:
            return 1
        return 2
    if source_count == 0:
        return 0
    if not vary:
        return source_count
    draw = stream.derive("r34:orig_count_straight").randbelow(100)
    if draw < 70:
        return 3
    if draw < 92:
        return 1
    return 2


def render_original_bill_count_surface(count: int, source_surface: str) -> str:
    """Render an integer `count` (`0..9`) preserving the source template's exact typography."""
    if count not in _COUNT_WORDS_UPPER:
        return str(count)
    word_upper = _COUNT_WORDS_UPPER[count]
    word_title = word_upper.title()
    word_lower = word_upper.lower()
    src = source_surface.strip()

    # Pattern 1: WORD (N), e.g. "THREE (3)", "Three (3)", "ZERO(0)"
    m = re.fullmatch(
        r"(?P<w>[A-Za-z]+)(?P<sp>\s*)\(\s*[0-9]\s*\)",
        src,
    )
    if m:
        w = word_upper if m["w"].isupper() else (word_title if m["w"].istitle() else word_lower)
        return f"{w}{m['sp']}({count})"

    # Pattern 2: N (WORD), e.g. "3 (THREE)", "3 (Three)"
    m = re.fullmatch(
        r"[0-9](?P<sp>\s*)\(\s*(?P<w>[A-Za-z]+)\s*\)",
        src,
    )
    if m:
        w = word_upper if m["w"].isupper() else (word_title if m["w"].istitle() else word_lower)
        return f"{count}{m['sp']}({w})"

    # Pattern 3: N / WORD or WORD / N, e.g. "0 / ZERO"
    m = re.fullmatch(r"[0-9](?P<sep>\s*/\s*)(?P<w>[A-Za-z]+)", src)
    if m:
        w = word_upper if m["w"].isupper() else (word_title if m["w"].istitle() else word_lower)
        return f"{count}{m['sep']}{w}"

    # Pattern 4: Sequence "1 Of THREE" or "1/THREE" or "1/3" (total is the second token)
    m = re.fullmatch(r"(?P<seq>[0-9]+\s*(?:of|/)\s*)(?P<tot>[A-Za-z]+|[0-9]+)", src, re.I)
    if m and count >= 1:
        tot = m["tot"]
        if tot.isdigit():
            return f"{m['seq']}{count}"
        w = word_upper if tot.isupper() else (word_title if tot.istitle() else word_lower)
        return f"{m['seq']}{w}"

    # Pattern 5: Zero-padded or bare integer ("03", "3", "0")
    if re.fullmatch(r"[0-9]{1,2}", src):
        return f"{count:02d}" if len(src) == 2 and src.startswith("0") else str(count)

    # Pattern 6: Bare word ("THREE", "Three", "ZERO")
    if re.fullmatch(r"[A-Za-z]+", src):
        return word_upper if src.isupper() else (word_title if src.istitle() else word_lower)

    return str(count)


def sample_consistent_service_mode(
    source_service_mode: Mapping[str, Any] | None,
    *,
    container_count: int,
    has_place_of_receipt: bool,
    has_place_of_delivery: bool,
    stream: DeterministicStream,
    vary: bool = False,
) -> ServiceModeV7 | None:
    """Validate and optionally sample `serviceMode` coherently with equipment and route layers.

    Layer dependencies:
      - `loadMode` is governed by the equipment layer (`container_count`):
        * `container_count == 0` -> never emit containerized `FCL`/`LCL`; keep `BREAKBULK` or drop.
        * `container_count >= 2` -> `FULL_CONTAINER_LOAD` (never `LCL` on multi-container loads).
        * `container_count == 1` -> `FULL_CONTAINER_LOAD`, `LESS_THAN_CONTAINER_LOAD`, `FCL_TO_LCL`,
          or `LCL_TO_FCL`.
      - `(originHandover, destinationHandover)` is governed by BOTH equipment and route layers:
        * `CONTAINER_YARD` / `CONTAINER_FREIGHT_STATION` require containerized shipments
          (`container_count >= 1`).
        * Inland `DOOR` / `RAIL_RAMP` pairs naturally with `placeOfReceipt` / `placeOfDelivery`.
    """
    if not source_service_mode:
        return None
    src = ServiceModeV7.model_validate(source_service_mode)
    load_mode: LoadModeCategory | None = src.loadMode
    orig_ho: OriginHandoverCategory | None = src.originHandover
    dest_ho: DestinationHandoverCategory | None = src.destinationHandover

    if container_count == 0:
        if load_mode in {
            "FULL_CONTAINER_LOAD",
            "LESS_THAN_CONTAINER_LOAD",
            "FCL_TO_LCL",
            "LCL_TO_FCL",
        }:
            load_mode = None
        if orig_ho in {"CONTAINER_YARD", "CONTAINER_FREIGHT_STATION"} or dest_ho in {
            "CONTAINER_YARD",
            "CONTAINER_FREIGHT_STATION",
        }:
            orig_ho, dest_ho = None, None
    else:
        if load_mode == "BREAKBULK":
            load_mode = "FULL_CONTAINER_LOAD"
        if container_count >= 2 and load_mode == "LESS_THAN_CONTAINER_LOAD":
            load_mode = "FULL_CONTAINER_LOAD"
        if vary and orig_ho is not None and dest_ho is not None:
            # Keep CY/CY dominant, allow realistic DOOR origin/dest when inland route nodes exist.
            draw = stream.derive("r34:handover_vary").randbelow(100)
            if has_place_of_receipt and orig_ho == "CONTAINER_YARD" and draw < 15:
                orig_ho = "DOOR"
            if has_place_of_delivery and dest_ho == "CONTAINER_YARD" and 15 <= draw < 25:
                dest_ho = "DOOR"

    if load_mode is None and orig_ho is None:
        return None
    return ServiceModeV7(
        loadMode=load_mode,
        originHandover=orig_ho,
        destinationHandover=dest_ho,
    )


def render_service_mode_surface(
    service_mode: ServiceModeV7,
    *,
    source_surface: str = "",
) -> str:
    """Render `serviceMode` into an authentic maritime surface string matching source style."""
    parts: list[str] = []
    if service_mode.loadMode is not None:
        raw_load = _LOAD_MODE_SHORT[service_mode.loadMode]
        if (
            service_mode.loadMode == "FULL_CONTAINER_LOAD"
            and re.fullmatch(r"\s*FCL\s*", source_surface, re.I)
        ):
            raw_load = "FCL"
        elif (
            service_mode.loadMode == "LESS_THAN_CONTAINER_LOAD"
            and re.fullmatch(r"\s*LCL\s*", source_surface, re.I)
        ):
            raw_load = "LCL"
        elif "-" in source_surface and "/" not in source_surface:
            raw_load = raw_load.replace("/", "-")
        parts.append(raw_load)

    if service_mode.originHandover is not None and service_mode.destinationHandover is not None:
        o_tok = _ORIGIN_HANDOVER_SHORT[service_mode.originHandover]
        d_tok = _DEST_HANDOVER_SHORT[service_mode.destinationHandover]
        if service_mode.originHandover == "DOOR" and "SD/" in source_surface.upper():
            o_tok = "SD"
        if " TO " in source_surface.upper():
            sep = " TO "
        elif re.search(
            r"\b(?:CY|CFS|DOOR|DR|SD|HOUSE|HSE|PORT|PIER|RAMP|RAIL|FI)\s*-\s*"
            r"(?:CY|CFS|DOOR|DR|SD|HOUSE|HSE|PORT|PIER|RAMP|RAIL|FO)\b",
            source_surface,
            re.I,
        ):
            sep = "-"
        else:
            sep = "/"
        parts.append(f"{o_tok}{sep}{d_tok}")

    return " ".join(parts)


def validate_r34_extension_consistency(
    target: Mapping[str, Any],
    *,
    raw_text: str,
    allow_negotiable_zero: bool = True,
) -> list[str]:
    """Fail-closed consistency check for R34 extension fields against target & OCR text."""
    issues: list[str] = []
    haystack = _norm_alnum(raw_text)

    booking = target.get("bookingNumber")
    if isinstance(booking, str) and booking.strip():
        needle = _norm_alnum(booking)
        if len(needle) >= 3 and needle not in haystack:
            issues.append(f"bookingNumber_not_grounded:{booking}")

    orig = target.get("numberOfOriginals")
    neg = target.get("negotiability")
    if isinstance(orig, int):
        if not allow_negotiable_zero and neg == "negotiable" and orig == 0:
            issues.append("negotiable_bl_with_zero_originals")
        header_window = raw_text[:800]
        if orig > 0 and _SEA_WAYBILL_TITLE_RE.search(header_window):
            issues.append(f"sea_waybill_title_with_positive_originals:{orig}")

    svc = target.get("serviceMode")
    if isinstance(svc, Mapping):
        try:
            parsed = ServiceModeV7.model_validate(svc)
        except Exception as exc:
            issues.append(f"invalid_serviceMode:{exc}")
            return issues
        n_ctrs = len(target.get("containerInformation") or ())
        if parsed.loadMode == "BREAKBULK" and n_ctrs > 0:
            issues.append(f"breakbulk_service_mode_with_{n_ctrs}_containers")
    return issues
