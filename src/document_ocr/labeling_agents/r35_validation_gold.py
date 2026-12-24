"""Two-pass cross-model Vision+OCR gold labeling and deterministic auditing for R35 real B/Ls.

Strictly preserves the PP-OCRv6 truth boundary:
  - Raw PP-OCRv6 text (`joinedRawText` / `bboxText`) is the sole source of extracted characters
    and facts. Page PNG rasters are provided ONLY to resolve visual box/column/row ownership,
    checkboxes, and multi-column reading order.
  - Pass 1 (e.g. `openai/gpt-6.2-sol`, reasoning=high) extracts a strict
    `BillOfLadingR35DirectTarget` JSON plus explicit warnings/eligibility metadata.
  - A deterministic zero-LLM R35 grounding & policy gate audits every identifier, ISO-6346 check
    digit, IMO check digit, SCAC heading requirement, CLDR country normalization, §17.2 marks
    ban-list, §17.5 physical handling ban-list, Egypt ACID ban, date captions, order-consignment
    negotiability, and container/placement alignment.
  - Pass 2 (independent model family, e.g. `anthropic/claude-sonnet-5.5`, reasoning=high)
    independently inspects the raw PP-OCRv6 text, Page PNGs, Pass 1 JSON, and deterministic
    findings, reports itemized audit findings, and emits the final audited canonical target.
  - All errors fail loudly after bounded retries; zero silent fallbacks.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import io
import json
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from document_ocr.label_schemas.bill_of_lading_r35 import order_r35_target
from document_ocr.labeling_agents.date_grounding import date_fidelity_findings
from document_ocr.labeling_agents.direct_grounding import order_consignment_candidates
from document_ocr.labeling_agents.source_casing import PrintedCaseIndex
from document_ocr.synthesis.container_semantics import review_source_equipment_surface
from document_ocr.synthesis.country_presentations import DEFAULT_MANIFEST_SHA256
from document_ocr.synthesis.country_presentations import Registry as CountryRegistry
from document_ocr.synthesis.direct_layout.r35_llm_linguistics import (
    OPENROUTER_CHAT_URL,
    load_openrouter_api_key,
)
from document_ocr.training.tasks import get_training_task

R35_TASK_NAME = "bill_of_lading_extraction_r35_reduced_direct"
PROMPT_VERSION = "r35_real_val_gold_v5"
DEFAULT_PASS1_MODEL = "anthropic/claude-haiku-5.5"
DEFAULT_PASS2_MODEL = "openai/gpt-6-luna"
DEFAULT_ADJUDICATOR_MODEL = "anthropic/claude-haiku-5.5"
DEFAULT_REASONING_EFFORT = "xhigh"
PipelineMode = Literal["guided_audit", "single_pass", "blind_dual_escalate"]

_STRICT = ConfigDict(extra="forbid")

# ---------------------------------------------------------------------------
# Deterministic R35 Grounding & Policy Verification Gate (Zero-LLM)
# ---------------------------------------------------------------------------

_ISO6346_VALUES: dict[str, int] = {
    "A": 10,
    "B": 12,
    "C": 13,
    "D": 14,
    "E": 15,
    "F": 16,
    "G": 17,
    "H": 18,
    "I": 19,
    "J": 20,
    "K": 21,
    "L": 23,
    "M": 24,
    "N": 25,
    "O": 26,
    "P": 27,
    "Q": 28,
    "R": 29,
    "S": 30,
    "T": 31,
    "U": 32,
    "V": 34,
    "W": 35,
    "X": 36,
    "Y": 37,
    "Z": 38,
}

_ISO_CTR_ANY_RE = re.compile(
    r"\b([A-Z]{3}[UJZ])[\s./-]*(\d{3})[\s./-]*(\d{3})[\s./-]*(\d)\b"
)
_SCAC_HEADING_RE = re.compile(r"\bSCAC\b", re.IGNORECASE)
_IMO_HEADING_NUM_RE = re.compile(
    r"\b(?:LLOYDS?\s*/?\s*)?IMO\s*(?:NO\.?|NUMBER|#|:)?\s*[:#/-]*\s*(\d{7})\b",
    re.IGNORECASE,
)
_EGYPT_ACID_RE = re.compile(r"^\d{19}$")
_IMPORTER_TAX_OCR_RE = re.compile(
    r"\b(?:EGYPTIAN\s+)?IMPORTER\s+(?:TAX(?:ATION)?\s*(?:ID|NO\.?|NUMBER|CODE)|VAT\s*(?:NO\.?|NUMBER)|REG(?:ISTRATION)?\s*(?:NO\.?|NR\.?))\s*[:#/-]*\s*([A-Z0-9-]{6,20})\b",
    re.IGNORECASE,
)

_HANDLING_BAN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "temperature_setpoint_in_handling",
        re.compile(
            r"(?:[+-]\s*\d+(?:\.\d+)?\s*°?\s*[CF]\b|"
            r"\b\d+(?:\.\d+)?\s*(?:°\s*[CF]|DEG\.?\s*(?:C|F|CEL|FAH)|CELSIUS|FAHRENHEIT)\b|"
            r"\bSET\s*(?:POINT|TEMP)\b|\bTEMP(?:ERATURE)?\s*[:=@]?\s*[+-]?\s*\d)",
            re.IGNORECASE,
        ),
    ),
    (
        "commercial_or_customs_clause_in_handling",
        re.compile(
            r"\b(?:BONDED\s+WAREHOUSE|IN\s+TRANSIT\s+TO|DEMURRAGE|DETENTION|FREE\s+DAYS?|"
            r"FREE\s+(?:TIME|HIRE)|TERMINAL\s+HANDLING|THC\b|DELIVERY\s+ORDER|"
            r"FREIGHT\s+(?:PREPAID|COLLECT|PAYABLE)|SURRENDER|TELEX\s+RELEASE|"
            r"EXPRESS\s+RELEASE|WAYBILL|VGM\b|VERIFIED\s+GROSS|CUSTOMS\s+CLEARANCE|"
            r"ORIGINAL\s+B/?L|WINTER\s+CLAUSE|LIABILITY|CONSIGNEE'?S?\s+ACCOUNT|"
            r"SHIPPER'?S?\s+LOAD|MERCHANT\s+HAULAGE|ETA\b|ETD\b)\b",
            re.IGNORECASE,
        ),
    ),
)

_MARKS_BAN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("iso_container_in_marks", re.compile(r"\b[A-Z]{3}[UJZ]\s*[-]?\s*\d{7}\b")),
    ("seal_caption_in_marks", re.compile(r"\bSEAL\s*(?:NO\.?|NUMBER|#|:)", re.IGNORECASE)),
    (
        "equipment_size_in_marks",
        re.compile(
            r"\b\d+\s*[X\u00d7*]\s*(?:20|40|45)\s*['\"]?\s*"
            r"(?:GP|HC|HQ|DV|RF|RH|OT|FR|DRY|REEFER|ISO\s*TANK)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "service_mode_in_marks",
        re.compile(
            r"\b(?:FCL\s*/\s*FCL|FCL\s*/\s*LCL|LCL\s*/\s*LCL|CY\s*/\s*CY|CY\s*/\s*CFS)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "stc_boilerplate_in_marks",
        re.compile(r"\b(?:SAID\s+TO\s+CONTAIN|S\.?T\.?C\.?)\b", re.IGNORECASE),
    ),
    (
        "acid_or_tax_in_marks",
        re.compile(
            r"\b(?:ACID\s*(?:NO\.?|:|#)?\s*\d{10,}|TAX\s*ID\s*[:#]|VAT\s*NO\.?\s*[:#])\b",
            re.IGNORECASE,
        ),
    ),
)

_ADDR_LEAK_RE = re.compile(
    r"(?:^\s*(?:ADD|ADDR|ADDRESS)\s*:|\b(?:TEL|TELEPHONE|PHONE|MOB|MOBILE|FAX|E-?MAIL|WEB|WEBSITE)\s*[:.]|"
    r"\b(?:VAT|TRN|CNPJ|CPF|USCI|EORI|GSTIN|GST|IEC|TAX\s*ID|TAX\s*NO|TIN|EIN|ABN|ACID)\s*[:#./]|"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})",
    re.IGNORECASE,
)

_CARDINAL_ONES: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_CARDINAL_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_WORD_NUM_TOKEN_RE = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|and)\b",
    re.IGNORECASE,
)
_WORD_NUM_RUN_RE = re.compile(
    r"\b(?:(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)"
    r"(?:[\s\-]+(?:and[\s\-]+)?)*)+\b",
    re.IGNORECASE,
)
_OCR_FLOAT_TOKEN_RE = re.compile(r"(?<!\d)\d+(?:[.,\s]\d{3})*(?:[.,]\d+)?(?!\d)")


def _extract_word_integers(text: str) -> set[int]:
    """Parse spelled-out English cardinal integers (e.g. 'ONE HUNDRED AND SIXTY THREE' -> 163)."""
    found: set[int] = set()
    for match in _WORD_NUM_RUN_RE.finditer(text):
        words = [
            w.lower() for w in _WORD_NUM_TOKEN_RE.findall(match.group(0)) if w.lower() != "and"
        ]
        if not words:
            continue
        total = 0
        current = 0
        valid = True
        for word in words:
            if word in _CARDINAL_ONES:
                current += _CARDINAL_ONES[word]
            elif word in _CARDINAL_TENS:
                current += _CARDINAL_TENS[word]
            elif word == "hundred":
                current = (current or 1) * 100
            elif word == "thousand":
                total += (current or 1) * 1000
                current = 0
            else:
                valid = False
                break
        if valid and (total + current) > 0:
            found.add(total + current)
    return found


def _extract_ocr_floats(text: str) -> list[float]:
    """Parse printed numeric scalars from OCR (supporting US and EU separators)."""
    values: list[float] = []
    for match in _OCR_FLOAT_TOKEN_RE.finditer(text):
        raw = match.group(0).replace(" ", "")
        if "," in raw and "." in raw:
            if raw.rfind(",") > raw.rfind("."):
                norm = raw.replace(".", "").replace(",", ".")
            else:
                norm = raw.replace(",", "")
        elif "," in raw:
            parts = raw.split(",")
            norm = raw.replace(",", "") if len(parts[-1]) == 3 else raw.replace(",", ".")
        else:
            norm = raw
        try:
            values.append(float(norm))
        except ValueError:
            continue
    return values


def _num_is_printed_in_ocr(
    val: int | float,
    *,
    raw_text: str,
    word_ints: set[int],
    ocr_floats: list[float],
) -> bool:
    """Verify a Pass A1 declared scalar appears printed in raw OCR (numeric or English words)."""
    if isinstance(val, int) or (isinstance(val, float) and val.is_integer()):
        iv = round(val)
        if iv in word_ints:
            return True
        s = str(iv)
        if len(s) >= 4:
            parts: list[str] = []
            rem = s
            while len(rem) > 3:
                parts.append(rem[-3:])
                rem = rem[:-3]
            parts.append(rem)
            parts.reverse()
            pat = r"(?<!\d)" + r"[.,\s]?".join(parts) + r"(?:[.,]0+)?(?!\d)"
        else:
            pat = r"(?<!\d)" + re.escape(s) + r"(?:[.,]0+)?(?!\d)"
        if re.search(pat, raw_text):
            return True
        return any(abs(fv - float(iv)) <= 1e-6 for fv in ocr_floats)
    s = f"{val:.6f}".rstrip("0").rstrip(".")
    if "." not in s:
        return _num_is_printed_in_ocr(
            int(s), raw_text=raw_text, word_ints=word_ints, ocr_floats=ocr_floats
        )
    ip, fp = s.split(".")
    if len(ip) >= 4:
        parts = []
        rem = ip
        while len(rem) > 3:
            parts.append(rem[-3:])
            rem = rem[:-3]
        parts.append(rem)
        parts.reverse()
        ipat = r"[.,\s]?".join(parts)
    else:
        ipat = re.escape(ip)
    pat = r"(?<!\d)" + ipat + r"[.,]" + re.escape(fp) + r"0*(?!\d)"
    if re.search(pat, raw_text):
        return True
    return any(abs(fv - float(val)) <= 1e-4 for fv in ocr_floats)


def _iter_literal_case_fields(target: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Collect literal OCR-cased fields checked by R33/R35 Pass A2."""
    out: list[tuple[str, str]] = []
    parties = target.get("parties")
    if isinstance(parties, Mapping):
        for role in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
            ent = parties.get(role)
            if isinstance(ent, Mapping):
                for fld in ("name", "addressLine"):
                    if isinstance(ent.get(fld), str):
                        out.append((f"parties.{role}.{fld}", ent[fld]))
        for idx, np_obj in enumerate(parties.get("notifyParties") or []):
            if isinstance(np_obj, Mapping):
                for fld in ("name", "addressLine"):
                    if isinstance(np_obj.get(fld), str):
                        out.append((f"parties.notifyParties[{idx}].{fld}", np_obj[fld]))
    transport = target.get("transport")
    if isinstance(transport, Mapping):
        for fld in ("carrierName", "vesselName"):
            if isinstance(transport.get(fld), str):
                out.append((f"transport.{fld}", transport[fld]))
    route = target.get("route")
    if isinstance(route, Mapping):
        for role, loc in route.items():
            if isinstance(loc, Mapping) and isinstance(loc.get("name"), str):
                out.append((f"route.{role}.name", loc["name"]))
    poi = target.get("placeOfIssue")
    if isinstance(poi, Mapping) and isinstance(poi.get("name"), str):
        out.append(("placeOfIssue.name", poi["name"]))
    for idx, g_obj in enumerate(target.get("goodsItemDetails") or []):
        if isinstance(g_obj, Mapping) and isinstance(g_obj.get("description"), str):
            out.append((f"goodsItemDetails[{idx}].description", g_obj["description"]))
    return out


def _compact_schema_json(schema_obj: Any) -> str:
    """Strip redundant Pydantic title keys and serialize compactly to cut prompt tokens."""

    def _strip_titles(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: _strip_titles(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [_strip_titles(item) for item in node]
        return node

    return json.dumps(_strip_titles(schema_obj), ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class R35DeterministicFinding:
    severity: Literal["error", "warning"]
    code: str
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "severity": self.severity,
            "code": self.code,
            "path": self.path,
            "message": self.message,
        }


def is_valid_iso6346(equipment_id: str) -> bool:
    """Validate 11-character ISO 6346 container identifier and its check digit."""
    if not re.fullmatch(r"[A-Z]{3}[UJZ][0-9]{7}", equipment_id):
        return False
    total = 0
    for idx, ch in enumerate(equipment_id[:10]):
        val = _ISO6346_VALUES[ch] if ch.isalpha() else int(ch)
        total += val * (1 << idx)
    expected = (total % 11) % 10
    return expected == int(equipment_id[10])


def is_valid_imo_number(imo: str) -> bool:
    """Validate 7-digit IMO ship identification number checksum."""
    if not re.fullmatch(r"[0-9]{7}", imo):
        return False
    checksum = sum(int(imo[i]) * (7 - i) for i in range(6)) % 10
    return checksum == int(imo[6])


def _compact_alnum(text: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", text.upper())


def _ocr_contains_identifier(
    ocr_text: str, value: str, *, allow_sep_normalization: bool = True
) -> bool:
    """Verify an identifier appears in raw PP-OCRv6 text (exact or separator-normalized)."""
    if not value:
        return False
    if value in ocr_text or value.upper() in ocr_text.upper():
        return True
    if not allow_sep_normalization:
        return False
    tokens = re.findall(r"[A-Z0-9]+", value.upper())
    if not tokens:
        return False
    # Allow OCR-present whitespace/hyphens/slashes/dots between adjacent characters or chunks.
    joined_chars = "".join(tokens)
    if len(joined_chars) >= 4:
        pattern = r"[\s./-]*".join(re.escape(ch) for ch in joined_chars)
        if re.search(pattern, ocr_text, re.IGNORECASE):
            return True
    return False


def _ocr_contains_phrase(ocr_text: str, phrase: str) -> bool:
    """Verify a multi-word OCR phrase appears in raw PP-OCRv6 allowing line-wrap whitespace."""
    cleaned = " ".join(phrase.split()).strip()
    if not cleaned:
        return False
    if cleaned in ocr_text:
        return True
    norm_ocr = " ".join(ocr_text.split())
    if cleaned in norm_ocr or cleaned.upper() in norm_ocr.upper():
        return True
    # Allow minor line-break/space differences around punctuation
    parts = [re.escape(tok) for tok in re.findall(r"\S+", cleaned)]
    if parts and re.search(r"\s+".join(parts), ocr_text, re.IGNORECASE):
        return True
    # Check alnum-compact fallback ONLY when >= 6 alnum chars (catches wrapped hyphen/space splits)
    compact = _compact_alnum(cleaned)
    return len(compact) >= 6 and compact in _compact_alnum(ocr_text)


def _iter_party_entries(parties: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    entries: list[tuple[str, Mapping[str, Any]]] = []
    for role in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
        val = parties.get(role)
        if isinstance(val, Mapping):
            entries.append((f"parties.{role}", val))
    for idx, np_obj in enumerate(parties.get("notifyParties") or []):
        if isinstance(np_obj, Mapping):
            entries.append((f"parties.notifyParties[{idx}]", np_obj))
    return entries


def normalize_r35_countries(
    target: Mapping[str, Any],
    country_registry: CountryRegistry,
) -> tuple[dict[str, Any], list[dict[str, str]], list[R35DeterministicFinding]]:
    """Normalize explicit country fields via the pinned CLDR registry; report unresolved values."""
    out = copy.deepcopy(dict(target))
    changes: list[dict[str, str]] = []
    findings: list[R35DeterministicFinding] = []

    def _norm_country(parent: dict[str, Any], path: str) -> None:
        raw = parent.get("country")
        if raw is None:
            return
        try:
            canonical = country_registry.normalized(str(raw))
        except ValueError as exc:
            findings.append(
                R35DeterministicFinding(
                    severity="error",
                    code="unresolved_country",
                    path=f"{path}.country",
                    message=f"Country {raw!r} is not recognized by the pinned CLDR registry: {exc}",
                )
            )
            return
        if canonical != raw:
            parent["country"] = canonical
            changes.append({"path": f"{path}.country", "before": str(raw), "after": canonical})

    parties = out.get("parties")
    if isinstance(parties, dict):
        for role in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
            obj = parties.get(role)
            if isinstance(obj, dict):
                _norm_country(obj, f"parties.{role}")
        for idx, np_obj in enumerate(parties.get("notifyParties") or []):
            if isinstance(np_obj, dict):
                _norm_country(np_obj, f"parties.notifyParties[{idx}]")

    route = out.get("route")
    if isinstance(route, dict):
        for loc_key in (
            "placeOfReceipt",
            "portOfLoading",
            "transshipmentPort",
            "portOfDischarge",
            "placeOfDelivery",
            "finalDestination",
        ):
            loc_obj = route.get(loc_key)
            if isinstance(loc_obj, dict):
                _norm_country(loc_obj, f"route.{loc_key}")

    place_of_issue = out.get("placeOfIssue")
    if isinstance(place_of_issue, dict):
        _norm_country(place_of_issue, "placeOfIssue")

    freight = out.get("freight")
    if isinstance(freight, dict) and isinstance(freight.get("paymentPlace"), dict):
        _norm_country(freight["paymentPlace"], "freight.paymentPlace")

    return out, changes, findings


def run_r35_deterministic_gate(
    target: Mapping[str, Any],
    joined_raw_text: str,
    *,
    country_registry: CountryRegistry,
) -> tuple[dict[str, Any] | None, list[R35DeterministicFinding]]:
    """Run all deterministic schema, OCR-grounding, and R35 Section 1-17 policy checks.

    Returns `(canonical_target_or_none, findings)`. Never silently modifies semantic facts other
    than pinned CLDR country normalization (which is logged separately) and key ordering.
    """
    findings: list[R35DeterministicFinding] = []
    r35_task = get_training_task(R35_TASK_NAME)

    # 1. Strict Pydantic validation & canonicalization
    try:
        canonical = r35_task.canonicalize(dict(target))
    except (ValidationError, ValueError) as exc:
        findings.append(
            R35DeterministicFinding(
                severity="error",
                code="schema_validation_error",
                path="$",
                message=str(exc),
            )
        )
        return None, findings

    # 2. Country CLDR registry validation (check if already canonical, report non-canonical/invalid)
    _, country_changes, country_findings = normalize_r35_countries(canonical, country_registry)
    findings.extend(country_findings)
    for ch in country_changes:
        findings.append(
            R35DeterministicFinding(
                severity="error",
                code="non_canonical_country",
                path=ch["path"],
                message=f"Country {ch['before']!r} must be CLDR-normalized to {ch['after']!r}.",
            )
        )

    # 3. DocumentType / Negotiability invariants
    doc_type = canonical.get("documentType")
    neg = canonical.get("negotiability")
    if doc_type == "SEA_WAYBILL" and neg != "non_negotiable":
        findings.append(
            R35DeterministicFinding(
                severity="error",
                code="swb_must_be_non_negotiable",
                path="negotiability",
                message=(
                    "documentType='SEA_WAYBILL' requires negotiability='non_negotiable', "
                    f"got {neg!r}."
                ),
            )
        )
    order_cands = order_consignment_candidates(joined_raw_text)
    if order_cands and doc_type != "SEA_WAYBILL" and neg != "negotiable":
        findings.append(
            R35DeterministicFinding(
                severity="warning",
                code="order_consignment_check",
                path="negotiability",
                message=(
                    f"OCR contains order-consignment wording {order_cands[:3]!r} while "
                    f"negotiability={neg!r}. Verify whether Consignee box is consigned 'To Order'."
                ),
            )
        )

    # 4. Top-level document identifiers grounding
    for id_field in (
        "billOfLadingNumber",
        "originalBillOfLadingNumber",
        "masterBillOfLadingNumber",
        "bookingNumber",
    ):
        val = canonical.get(id_field)
        if isinstance(val, str) and not _ocr_contains_identifier(joined_raw_text, val):
            findings.append(
                R35DeterministicFinding(
                    severity="error",
                    code="ungrounded_identifier",
                    path=id_field,
                    message=(
                        f"{id_field}={val!r} was not found in raw PP-OCRv6 text "
                        "(possible image repair or hallucination)."
                    ),
                )
            )

    # 5. Transport checks (carrierName, SCAC carrierCode, IMO check digit)
    transport = canonical.get("transport") or {}
    if isinstance(transport, Mapping):
        c_name = transport.get("carrierName")
        if isinstance(c_name, str) and not _ocr_contains_phrase(joined_raw_text, c_name):
            findings.append(
                R35DeterministicFinding(
                    severity="warning",
                    code="carrier_name_not_verbatim",
                    path="transport.carrierName",
                    message=(
                        f"carrierName={c_name!r} not found verbatim in raw PP-OCRv6 text; "
                        "verify OCR truth boundary."
                    ),
                )
            )
        c_code = transport.get("carrierCode")
        if isinstance(c_code, str):
            if not _SCAC_HEADING_RE.search(joined_raw_text):
                findings.append(
                    R35DeterministicFinding(
                        severity="error",
                        code="carrier_code_without_scac_heading",
                        path="transport.carrierCode",
                        message=(
                            f"carrierCode={c_code!r} emitted without an explicit 'SCAC' heading "
                            "in PP-OCRv6 text (§17.1 forbids inferring SCAC from B/L prefix)."
                        ),
                    )
                )
            if not _ocr_contains_identifier(joined_raw_text, c_code, allow_sep_normalization=False):
                findings.append(
                    R35DeterministicFinding(
                        severity="error",
                        code="ungrounded_carrier_code",
                        path="transport.carrierCode",
                        message=f"carrierCode={c_code!r} not found in raw PP-OCRv6 text.",
                    )
                )
        imo = transport.get("vesselImoNumber")
        if isinstance(imo, str):
            if not is_valid_imo_number(imo):
                findings.append(
                    R35DeterministicFinding(
                        severity="error",
                        code="invalid_imo_checksum",
                        path="transport.vesselImoNumber",
                        message=(
                            f"vesselImoNumber={imo!r} fails 7-digit IMO check-digit validation."
                        ),
                    )
                )
            if not _ocr_contains_identifier(joined_raw_text, imo):
                findings.append(
                    R35DeterministicFinding(
                        severity="error",
                        code="ungrounded_imo",
                        path="transport.vesselImoNumber",
                        message=f"vesselImoNumber={imo!r} not found in raw PP-OCRv6 text.",
                    )
                )
        else:
            for imo_match in _IMO_HEADING_NUM_RE.finditer(joined_raw_text):
                cand_imo = imo_match.group(1)
                if is_valid_imo_number(cand_imo):
                    findings.append(
                        R35DeterministicFinding(
                            severity="warning",
                            code="unextracted_vessel_imo",
                            path="transport.vesselImoNumber",
                            message=(
                                f"Raw PP-OCRv6 prints valid checksummed IMO number {cand_imo!r} "
                                "next to an IMO heading, but transport.vesselImoNumber was omitted."
                            ),
                        )
                    )
                    break

    # 6. Parties: identifiers grounding + Egypt ACID ban + address hygiene + contacts grounding
    parties = canonical.get("parties") or {}
    if isinstance(parties, Mapping):
        for p_path, p_obj in _iter_party_entries(parties):
            addr = p_obj.get("addressLine")
            if isinstance(addr, str) and _ADDR_LEAK_RE.search(addr):
                findings.append(
                    R35DeterministicFinding(
                        severity="warning",
                        code="address_hygiene_leak",
                        path=f"{p_path}.addressLine",
                        message=(
                            f"addressLine={addr!r} may retain a caption/phone/email/tax-ID token; "
                            "verify separation into contactDetails / partyIdentifiers."
                        ),
                    )
                )
            for pi_idx, pid in enumerate(p_obj.get("partyIdentifiers") or []):
                if not isinstance(pid, Mapping):
                    continue
                val = str(pid.get("value") or "")
                pi_path = f"{p_path}.partyIdentifiers[{pi_idx}].value"
                # Egypt ACID numbers are strictly 19 numeric digits (not alphanumeric CN-02-...E).
                sep_stripped = re.sub(r"[\s./-]+", "", val)
                if _EGYPT_ACID_RE.fullmatch(sep_stripped):
                    findings.append(
                        R35DeterministicFinding(
                            severity="error",
                            code="egypt_acid_in_party_identifiers",
                            path=pi_path,
                            message=(
                                f"partyIdentifier value={val!r} is a 19-digit Egypt ACID "
                                "shipment number (§17.1 excludes ACID from partyIdentifiers)."
                            ),
                        )
                    )
                if not _ocr_contains_identifier(joined_raw_text, val):
                    findings.append(
                        R35DeterministicFinding(
                            severity="error",
                            code="ungrounded_party_identifier",
                            path=pi_path,
                            message=(
                                f"partyIdentifier value={val!r} not found in raw PP-OCRv6 text."
                            ),
                        )
                    )
            cd = p_obj.get("contactDetails")
            if isinstance(cd, Mapping):
                for ck in ("phoneNumbers", "emailAddresses", "websiteUrls"):
                    for c_idx, c_val in enumerate(cd.get(ck) or []):
                        if not isinstance(c_val, str):
                            continue
                        c_path = f"{p_path}.contactDetails.{ck}[{c_idx}]"
                        if ck == "emailAddresses" and (
                            any(ch.isspace() for ch in c_val)
                            or c_val.count("@") != 1
                            or "." not in c_val.split("@", 1)[1]
                        ):
                            findings.append(
                                R35DeterministicFinding(
                                    severity="error",
                                    code="invalid_email_format",
                                    path=c_path,
                                    message=(
                                        f"Email {c_val!r} is OCR-corrupted or lacks valid "
                                        "user@domain.tld syntax; omit and log "
                                        "image_only_value_omitted (never fabricate '@')."
                                    ),
                                )
                            )
                        if not _ocr_contains_identifier(joined_raw_text, c_val):
                            findings.append(
                                R35DeterministicFinding(
                                    severity="warning",
                                    code="ungrounded_contact",
                                    path=c_path,
                                    message=(
                                        f"Contact value {c_val!r} not found cleanly "
                                        "in raw PP-OCRv6 text."
                                    ),
                                )
                            )

    # Check if an explicit Importer Tax ID in cargo body was left unattached to the importer role
    # (role-scoped so attaching an importer Tax ID to a Bank consignee/shipper triggers a warning).
    importer_emitted_pids: set[str] = set()
    bank_consignee_pids: set[str] = set()
    cng_obj = parties.get("consignee") if isinstance(parties, Mapping) else None
    cng_name_u = str(cng_obj.get("name") or "").upper() if isinstance(cng_obj, Mapping) else ""
    cng_is_bank_or_to = bool(
        cng_obj is None
        or not cng_name_u.strip()
        or any(
            tok in cng_name_u
            for tok in ("BANK", "BANQUE", "CREDIT AGRICOLE", "TO ORDER", "TO THE ORDER")
        )
    )
    if isinstance(parties, Mapping):
        if isinstance(cng_obj, Mapping):
            target_set = bank_consignee_pids if cng_is_bank_or_to else importer_emitted_pids
            for pid in cng_obj.get("partyIdentifiers") or []:
                if isinstance(pid, Mapping) and pid.get("value"):
                    target_set.add(_compact_alnum(str(pid["value"])))
        np_list = parties.get("notifyParties")
        if isinstance(np_list, list) and np_list and isinstance(np_list[0], Mapping):
            for pid in np_list[0].get("partyIdentifiers") or []:
                if isinstance(pid, Mapping) and pid.get("value"):
                    importer_emitted_pids.add(_compact_alnum(str(pid["value"])))
    for imp_match in _IMPORTER_TAX_OCR_RE.finditer(joined_raw_text):
        cand_id = imp_match.group(1).strip("-")
        if _EGYPT_ACID_RE.fullmatch(re.sub(r"[\s./-]+", "", cand_id)):
            continue
        if len(re.sub(r"\D+", "", cand_id)) < 6:
            continue
        cand_norm = _compact_alnum(cand_id)
        if cand_norm in bank_consignee_pids and cand_norm not in importer_emitted_pids:
            findings.append(
                R35DeterministicFinding(
                    severity="warning",
                    code="importer_tax_id_on_bank_consignee",
                    path="parties.consignee.partyIdentifiers",
                    message=(
                        f"Importer tax/reg ID {cand_id!r} ({imp_match.group(0)!r}) is attached to "
                        "a Bank/TO-ORDER consignee instead of notifyParties[0]."
                    ),
                )
            )
        elif cand_norm not in importer_emitted_pids:
            findings.append(
                R35DeterministicFinding(
                    severity="warning",
                    code="unattached_importer_tax_id",
                    path="parties",
                    message=(
                        f"OCR prints importer tax/reg ID {cand_id!r} ({imp_match.group(0)!r}) "
                        "not attached to consignee or notifyParties[0]. "
                        "On Bank-L/C or TO ORDER B/Ls, attach Importer Tax ID to notifyParties[0]."
                    ),
                )
            )

    # 7. Containers: ISO-6346 check digit + OCR literal grounding + equipment reconciliation + seals
    containers = canonical.get("containerInformation") or []
    emitted_ctr_ids: list[str] = []
    for c_idx, ctr in enumerate(containers):
        if not isinstance(ctr, Mapping):
            continue
        c_path = f"containerInformation[{c_idx}]"
        eq_id = str(ctr.get("equipmentIdentifier") or "")
        emitted_ctr_ids.append(eq_id)
        if not is_valid_iso6346(eq_id):
            findings.append(
                R35DeterministicFinding(
                    severity="error",
                    code="invalid_iso6346_check_digit",
                    path=f"{c_path}.equipmentIdentifier",
                    message=f"equipmentIdentifier={eq_id!r} fails ISO 6346 check-digit validation.",
                )
            )
        if not _ocr_contains_identifier(joined_raw_text, eq_id):
            findings.append(
                R35DeterministicFinding(
                    severity="error",
                    code="ungrounded_equipment_identifier",
                    path=f"{c_path}.equipmentIdentifier",
                    message=(
                        f"equipmentIdentifier={eq_id!r} is NOT present in raw PP-OCRv6 text! "
                        "Never repair an OCR-corrupted container ID from image; omit it and warn."
                    ),
                )
            )
        # Check whether a retained typeDescription actually maps cleanly via container_semantics
        td = ctr.get("typeDescription")
        if isinstance(td, str):
            obs = review_source_equipment_surface(
                td,
                temperature_present=ctr.get("temperatureSetpoint") is not None,
                carrier_name=None,
            )
            if obs.type_category is not None:
                findings.append(
                    R35DeterministicFinding(
                        severity="warning",
                        code="unnormalized_container_type_description",
                        path=f"{c_path}.typeDescription",
                        message=(
                            f"typeDescription={td!r} maps to sizeCategory={obs.size_category!r}, "
                            f"typeCategory={obs.type_category!r} ({obs.review_rule})."
                        ),
                    )
                )
        for s_idx, seal in enumerate(ctr.get("seals") or []):
            if not isinstance(seal, Mapping):
                continue
            s_num = str(seal.get("sealNumber") or "")
            if not _ocr_contains_identifier(joined_raw_text, s_num):
                findings.append(
                    R35DeterministicFinding(
                        severity="error",
                        code="ungrounded_seal_number",
                        path=f"{c_path}.seals[{s_idx}].sealNumber",
                        message=f"sealNumber={s_num!r} not found in raw PP-OCRv6 text.",
                    )
                )

    # Check if valid ISO-6346 containers appear in OCR that were missed by extraction
    ocr_valid_ctrs: list[str] = []
    seen_ocr_ctrs: set[str] = set()
    for match in _ISO_CTR_ANY_RE.finditer(joined_raw_text):
        cand = re.sub(r"[\s-]+", "", match.group(0))
        if is_valid_iso6346(cand) and cand not in seen_ocr_ctrs:
            seen_ocr_ctrs.add(cand)
            ocr_valid_ctrs.append(cand)
    missed_ctrs = [c for c in ocr_valid_ctrs if c not in set(emitted_ctr_ids)]
    if missed_ctrs:
        findings.append(
            R35DeterministicFinding(
                severity="warning",
                code="possible_missed_iso_containers",
                path="containerInformation",
                message=(
                    "Valid ISO-6346 container ID(s) appear in raw PP-OCRv6 but are not in "
                    f"containerInformation: {missed_ctrs!r}. Verify shipment ownership."
                ),
            )
        )

    # 8. Goods items: HS codes, DG UN numbers, §17.2 marks, §17.5 handling, placement
    goods_list = canonical.get("goodsItemDetails") or []
    placed_ctr_ids: set[str] = set()
    for g_idx, g_obj in enumerate(goods_list):
        if not isinstance(g_obj, Mapping):
            continue
        g_path = f"goodsItemDetails[{g_idx}]"
        for h_idx, hs in enumerate(g_obj.get("hsCodes") or []):
            if isinstance(hs, str) and not _ocr_contains_identifier(joined_raw_text, hs):
                findings.append(
                    R35DeterministicFinding(
                        severity="error",
                        code="ungrounded_hs_code",
                        path=f"{g_path}.hsCodes[{h_idx}]",
                        message=f"HS code {hs!r} not found in raw PP-OCRv6 text.",
                    )
                )
        for dg_idx, dg in enumerate(g_obj.get("dangerousGoods") or []):
            if isinstance(dg, Mapping):
                un_no = dg.get("unNumber")
                if isinstance(un_no, str) and un_no not in joined_raw_text:
                    findings.append(
                        R35DeterministicFinding(
                            severity="error",
                            code="ungrounded_un_number",
                            path=f"{g_path}.dangerousGoods[{dg_idx}].unNumber",
                            message=f"DG unNumber={un_no!r} not found in raw PP-OCRv6 text.",
                        )
                    )
        for m_idx, mk in enumerate(g_obj.get("marksAndNumbers") or []):
            if not isinstance(mk, str):
                continue
            m_path = f"{g_path}.marksAndNumbers[{m_idx}]"
            if not _ocr_contains_phrase(joined_raw_text, mk):
                findings.append(
                    R35DeterministicFinding(
                        severity="warning",
                        code="ungrounded_mark",
                        path=m_path,
                        message=(
                            f"marksAndNumbers entry {mk!r} not found verbatim in raw PP-OCRv6 text."
                        ),
                    )
                )
            for ban_code, ban_re in _MARKS_BAN_PATTERNS:
                if ban_re.search(mk):
                    findings.append(
                        R35DeterministicFinding(
                            severity="error",
                            code=ban_code,
                            path=m_path,
                            message=f"marksAndNumbers entry {mk!r} violates §17.2 ({ban_code}).",
                        )
                    )
        for hi_idx, hi in enumerate(g_obj.get("handlingInstructions") or []):
            if not isinstance(hi, str):
                continue
            hi_path = f"{g_path}.handlingInstructions[{hi_idx}]"
            if not _ocr_contains_phrase(joined_raw_text, hi):
                findings.append(
                    R35DeterministicFinding(
                        severity="warning",
                        code="ungrounded_handling_instruction",
                        path=hi_path,
                        message=(
                            f"handlingInstructions entry {hi!r} not found verbatim "
                            "in raw PP-OCRv6 text."
                        ),
                    )
                )
            for ban_code, ban_re in _HANDLING_BAN_PATTERNS:
                if ban_re.search(hi):
                    findings.append(
                        R35DeterministicFinding(
                            severity="error",
                            code=ban_code,
                            path=hi_path,
                            message=(
                                f"handlingInstructions entry {hi!r} violates §17.5 ({ban_code})."
                            ),
                        )
                    )
        for sp in g_obj.get("splitGoodsPlacement") or []:
            if isinstance(sp, Mapping) and sp.get("equipmentIdentifier"):
                placed_ctr_ids.add(str(sp["equipmentIdentifier"]))

    if emitted_ctr_ids:
        unplaced = [c for c in emitted_ctr_ids if c not in placed_ctr_ids]
        if unplaced:
            findings.append(
                R35DeterministicFinding(
                    severity="warning",
                    code="containers_missing_split_goods_placement",
                    path="goodsItemDetails[].splitGoodsPlacement",
                    message=(
                        f"Emitted container(s) {unplaced!r} are not linked in any "
                        "goodsItemDetails[].splitGoodsPlacement "
                        "(Val-60 links 100% of containerized shipments)."
                    ),
                )
            )

    # Check if raw PP-OCRv6 prints any valid ISO-6346 container ID (even with ./- separators)
    # that was omitted from containerInformation[].
    emitted_ctr_set = set(emitted_ctr_ids)
    missed_valid_ctrs: list[str] = []
    for cm in _ISO_CTR_ANY_RE.finditer(joined_raw_text):
        cand_ctr = "".join(cm.groups())
        if (
            cand_ctr not in emitted_ctr_set
            and cand_ctr not in missed_valid_ctrs
            and is_valid_iso6346(cand_ctr)
        ):
            missed_valid_ctrs.append(cand_ctr)
    if missed_valid_ctrs:
        findings.append(
            R35DeterministicFinding(
                severity="warning",
                code="unextracted_valid_iso_container",
                path="containerInformation",
                message=(
                    f"Raw PP-OCRv6 contains valid checksummed ISO-6346 container ID(s) "
                    f"{missed_valid_ctrs!r} (possibly formatted with spaces/hyphens/dots/slashes) "
                    "that were omitted from containerInformation."
                ),
            )
        )

    # 9. Captioned date fidelity diagnostics (existing repo date_grounding.py)
    for df in date_fidelity_findings(canonical, joined_raw_text):
        findings.append(
            R35DeterministicFinding(
                severity="warning",
                code="date_caption_check",
                path=df.field,
                message=f"{df.explanation} {df.suggestedCorrection}",
            )
        )

    # 10. Freight paymentPlace sanity (avoid generic "DESTINATION")
    freight = canonical.get("freight")
    if isinstance(freight, Mapping):
        pp = freight.get("paymentPlace")
        if isinstance(pp, Mapping) and str(pp.get("name") or "").strip().upper() == "DESTINATION":
            findings.append(
                R35DeterministicFinding(
                    severity="error",
                    code="generic_destination_payment_place",
                    path="freight.paymentPlace",
                    message=(
                        "freight.paymentPlace='DESTINATION' is generic destination wording "
                        "(Val-60 sets freight.paymentArrangement='collect' and omits paymentPlace)."
                    ),
                )
            )

    # 11. Pass A1 Declared-Totals-Only check (NO unprinted arithmetic sums across containers/rows)
    word_ints = _extract_word_integers(joined_raw_text)
    ocr_floats = _extract_ocr_floats(joined_raw_text)
    for gi, g_obj in enumerate(canonical.get("goodsItemDetails") or []):
        if not isinstance(g_obj, Mapping):
            continue
        g_path = f"goodsItemDetails[{gi}]"
        for pi, pkg in enumerate(g_obj.get("numberAndTypeOfPackages") or []):
            if not isinstance(pkg, Mapping):
                continue
            qty = pkg.get("packageQuantity")
            if isinstance(qty, int) and not _num_is_printed_in_ocr(
                qty, raw_text=joined_raw_text, word_ints=word_ints, ocr_floats=ocr_floats
            ):
                findings.append(
                    R35DeterministicFinding(
                        severity="error",
                        code="unprinted_computed_total",
                        path=f"{g_path}.numberAndTypeOfPackages[{pi}].packageQuantity",
                        message=(
                            f"Pass A1 violation: packageQuantity={qty} is NOT printed in raw "
                            "PP-OCRv6 (never sum per-container/per-row counts into an unprinted "
                            "aggregate; omit packageQuantity and keep per-container counts in "
                            "splitGoodsPlacement)."
                        ),
                    )
                )
        for fld in ("grossWeight", "netWeight", "volume"):
            m_obj = g_obj.get(fld)
            if isinstance(m_obj, Mapping) and isinstance(m_obj.get("value"), (int, float)):
                val = m_obj["value"]
                if not _num_is_printed_in_ocr(
                    val, raw_text=joined_raw_text, word_ints=word_ints, ocr_floats=ocr_floats
                ):
                    findings.append(
                        R35DeterministicFinding(
                            severity="error",
                            code="unprinted_computed_total",
                            path=f"{g_path}.{fld}.value",
                            message=(
                                f"Pass A1 violation: {fld}.value={val} is NOT printed in raw "
                                "PP-OCRv6 (never arithmetically sum per-container/per-row measures "
                                "into an absent grand total; omit the unprinted aggregate)."
                            ),
                        )
                    )

    # 12. Pass A2 Exact Source Casing check (unique unambiguous printed OCR case)
    case_index = PrintedCaseIndex(joined_raw_text)
    for f_path, f_val in _iter_literal_case_fields(canonical):
        variants = case_index.variants(f_val)
        if len(variants) == 1 and variants[0] != f_val:
            findings.append(
                R35DeterministicFinding(
                    severity="warning",
                    code="source_casing_mismatch",
                    path=f_path,
                    message=(
                        f"Literal casing differs from unambiguous raw PP-OCRv6 printing: "
                        f"emitted {f_val!r} vs printed {variants[0]!r}."
                    ),
                )
            )

    return canonical, findings


# ---------------------------------------------------------------------------
# Strict API Response Envelopes (Pass 1 & Pass 2)
# ---------------------------------------------------------------------------


class LabelingWarning(BaseModel):
    model_config = _STRICT

    code: Literal[
        "ambiguous_ocr_candidates",
        "image_only_value_omitted",
        "schema_cannot_represent",
        "ocr_typo_preserved",
        "policy_edge_case",
    ]
    path: str = Field(min_length=1)
    detail: str = Field(min_length=1)


class Pass1ExtractionEnvelope(BaseModel):
    model_config = _STRICT

    eligible: bool
    ineligibleReason: str | None = None
    target: dict[str, Any] | None = None
    warnings: list[LabelingWarning] = Field(default_factory=list)


class AuditFindingItem(BaseModel):
    model_config = _STRICT

    path: str = Field(min_length=1)
    category: Literal[
        "ocr_truth_boundary_violation",
        "missed_ocr_fact",
        "wrong_value_or_role",
        "policy_violation",
        "normalization_error",
        "confirmed_warning",
    ]
    action: Literal["fixed", "kept_with_note"]
    explanation: str = Field(min_length=1)


class Pass2AuditEnvelope(BaseModel):
    model_config = _STRICT

    eligible: bool
    ineligibleReason: str | None = None
    verdict: Literal["pass", "corrected", "ineligible"]
    auditFindings: list[AuditFindingItem] = Field(default_factory=list)
    warnings: list[LabelingWarning] = Field(default_factory=list)
    auditedTarget: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Locked R35 System Prompts (Pass 1 Extractor & Pass 2 Adversarial Auditor)
# ---------------------------------------------------------------------------


def build_r35_policy_prompt() -> str:
    """Build the authoritative, zero-contradiction R35 Section 1-17 extraction policy prompt."""
    schema_obj = json.loads(get_training_task(R35_TASK_NAME).prompt_schema_json())
    schema_json = _compact_schema_json(schema_obj)
    return f"""You are a senior maritime trade-compliance gold-dataset annotator creating
EVALUATION GOLD labels for the locked R35 Bill of Lading direct-extraction contract
(`bill_of_lading_extraction_r35_reduced_direct`).

### 1. ABSOLUTE OCR TRUTH BOUNDARY (NON-NEGOTIABLE)
- You receive BOTH (a) exact page-ordered PP-OCRv6 text with normalized 0..1000 bounding boxes
  (`<text> || x1,y1,x2,y2`) and (b) the rendered page PNG image(s).
- **PP-OCRv6 text (left of ` || `) is the SOLE source of target characters and facts.**
- The PNG image(s) are provided ONLY to resolve visual box/column/row ownership, checkboxes,
  crossed-out text, and multi-column reading order.
- **NEVER** repair OCR typos, **NEVER** replace a misread OCR character from the image (for
  example, if PP-OCRv6 reads `0TPU6538186` with leading digit `0` instead of `O`, you MUST NOT
  emit `OTPU6538186` unless `OTPU6538186` appears intact elsewhere in PP-OCRv6!), and **NEVER**
  extract text visible only on the PNG image that is missing from PP-OCRv6.
- Preserve OCR-printed casing, diacritics, and punctuation on human-readable text fields
  (`parties.*.name`, `parties.*.addressLine`, `route.*.name`, `placeOfIssue.name`,
  `transport.carrierName`, `transport.vesselName`, `goodsItemDetails[].description`,
  `marksAndNumbers[]`, `handlingInstructions[]`, `origin.name`).
- If an image-visible fact is missing or fatally corrupted in PP-OCRv6 (such as a container ID
  that fails ISO-6346 because of an OCR typo), OMIT it from `target` and record a warning with
  `code: "image_only_value_omitted"`.

### 2. ELIGIBILITY
- Set `eligible: true` for any single-shipment maritime transport document (Bill of Lading,
  Sea Waybill, House/Master B/L, Multimodal/Combined Transport Document). Back-page Terms &
  Conditions or rider/continuation pages of the SAME B/L are normal and eligible (ignore legal
  T&C clauses when extracting shipment facts).
- Set `eligible: false` ONLY if the PDF is NOT a maritime B/L/SWB or merges multiple distinct
  B/Ls with different B/L numbers.

### 3. LOCKED R35 FIELD-BY-FIELD POLICY (ALIGNED WITH REAL-VAL-60 GOLD)
- **Omit absent optional fields** (do NOT emit `null` or empty arrays/objects, EXCEPT:
  1. `negotiability` is REQUIRED (`"negotiable"`, `"non_negotiable"`, or `null`), and
  2. `notifyParties[]` items MUST emit `"sameAs": null` when printing full details, OR ONLY
     `{{"sameAs": "consignee"}}` / `{{"sameAs": "shipper"}}` when literally stating
     "SAME AS CONSIGNEE" / "SAME AS SHIPPER" with no separate address/party data).
- **`documentType`**:
  - `"SEA_WAYBILL"` if banner/title explicitly says `SEA WAYBILL`, `NON-NEGOTIABLE WAYBILL`,
    `NON-NEGOTIABLE SEA WAYBILL`, `WAYBILL`, or `SEA WAY BILL OF LADING`.
  - `"MULTIMODAL_TRANSPORT_DOCUMENT"` if banner/title explicitly says
    `MULTIMODAL TRANSPORT DOCUMENT` or `MULTI-MODAL TRANSPORT DOCUMENT`.
  - `"HOUSE_BILL_OF_LADING"` if banner/title explicitly says `HOUSE BILL OF LADING` / `HBL`.
  - `"MASTER_BILL_OF_LADING"` if banner/title explicitly says `MASTER BILL OF LADING` / `MBL`.
  - `"BILL_OF_LADING"` for standard `BILL OF LADING`, `COMBINED TRANSPORT BILL OF LADING`,
    `OCEAN BILL OF LADING`, `COMBICONBILL`, `CONGENBILL`,
    `BILL OF LADING FOR OCEAN TRANSPORT OR MULTIMODAL TRANSPORT`.
- **`negotiability`** (REQUIRED):
  - `"non_negotiable"` for ALL `SEA_WAYBILL` documents, and for any B/L consigned to a named
    consignee without order wording (ignore boilerplate `"not negotiable unless consigned to
    order"`).
  - `"negotiable"` ONLY when the Consignee box itself is explicitly an order consignment
    (`TO ORDER`, `TO THE ORDER`, `TO ORDER OF <bank/party>`, `TO THE ORDER OF <bank/party>`).
    A copy stamp (`NON-NEGOTIABLE COPY` / `COPY NOT NEGOTIABLE`) on an order-consigned B/L
    indicates copy status, NOT straight consignment, so keep `"negotiable"` if the consignee
    is `"TO ORDER..."` (unless the document is a `SEA_WAYBILL`).
- **Top-level IDs**: `billOfLadingNumber`, `originalBillOfLadingNumber`,
  `masterBillOfLadingNumber`, `bookingNumber`. Strip caption prefixes (`B/L No.`, `No.:`).
  NEVER copy `billOfLadingNumber` into `bookingNumber` unless OCR explicitly prints it under a
  Booking heading.
- **`parties`** (`shipper`, `consignee`, `notifyParties[]`, `forwardingAgent`,
  `deliveryAgent`, `consolidator`):
  - **Order consignee rule**:
    - If Consignee is bare `TO ORDER` / `TO THE ORDER` with no named entity: set
      `negotiability: "negotiable"` and OMIT `parties.consignee`.
    - If Consignee is `TO THE ORDER OF <NAMED BANK/COMPANY>` (e.g.
      `TO THE ORDER OF NATIONAL BANK OF EGYPT ALEXANDRIA BRANCH`): set
      `negotiability: "negotiable"` and extract `parties.consignee.name` as the named entity
      WITHOUT the `TO THE ORDER OF` prefix (using exact OCR wording).
  - **`addressLine`**: Join OCR street/city/postal/country address lines with single spaces.
    Strip field captions (`ADD:`, `ADDRESS:`), contact lines (`TEL:`, `FAX:`, `EMAIL:`,
    `CONTACT:`, `ATTN:`), and tax/registration ID lines (`VAT:`, `TAX ID:`, `CNPJ:`, `GSTIN:`,
    `USCI:`, `ACID:`). Retain the OCR-printed country name inside `addressLine` if printed
    inline as part of the address.
  - **`country`**: UPPERCASE canonical English CLDR name (`"EGYPT"`, `"UNITED ARAB EMIRATES"`,
    `"UNITED STATES"`, `"UNITED KINGDOM"`, `"CHINA"`, `"NETHERLANDS"`, `"INDIA"`, `"TURKEY"`,
    `"BRAZIL"`, `"SWITZERLAND"`, `"GERMANY"`, `"ITALY"`, `"SWEDEN"`, etc.) ONLY when a country
    name or abbreviation (`UAE`, `U.A.E.`, `USA`, `P.R. CHINA`, `EGYPT`, etc.) is explicitly
    printed in that party/location block. NEVER infer country from city alone!
  - **`contactDetails`**: `contactName` (strip `ATTN:`/`CONTACT:`/`CONTACT PERSON:` prefix;
    when multiple contact persons are listed for the same party, join ALL of them in OCR order
    with `"; "`, e.g. `"MOHAMED TOHAMY.; NABIL FATHY"`), `phoneNumbers[]` (exclude fax-only
    numbers; keep `TEL/FAX` shared numbers), `emailAddresses[]`, `websiteUrls[]`.
  - **`partyIdentifiers[]`**: Use the exact 10-value `identifierType` enum. Strip label
    prefixes (`VAT NO:`, `TAX ID:`, `GSTIN/UIN:`, `CNPJ/CPF:`) and emit verbatim OCR value.
    - Map 18-character Chinese `91...` credit codes (`REGISTRATION NO: 91...`, `USCI`,
      `VAT NO: 91...`) to `UNIFIED_SOCIAL_CREDIT_CODE` when clearly a Chinese 18-char USCI.
    - Map `VAT`, `TVA`, `BTW` to `VALUE_ADDED_TAX_NUMBER`; UAE `TRN` and India `GST` / `GSTIN` ->
      `TAX_REGISTRATION_NUMBER` (matching `bill_of_lading_r35.py` and §17.3); Egypt `TAX ID` /
      `TAX CODE` / `TAX NO` -> `TAX_IDENTIFICATION_NUMBER`; Egypt `VAT` -> `VALUE_ADDED_TAX_NUMBER`;
      Brazil `CNPJ` -> `TAX_IDENTIFICATION_NUMBER`; `IEC` / `EXPORTER REGISTRATION NUMBER` ->
      `IMPORTER_EXPORTER_REGISTRATION_NUMBER`; `CRN` / `C.R. NO.` / `COMMERCIAL REG` /
      `COMPANY REGISTRATION NUMBER` -> `COMMERCIAL_REGISTRATION_NUMBER`; `EORI` ->
      `ECONOMIC_OPERATOR_REGISTRATION_NUMBER`.
    - **STRICTLY EXCLUDE** US `FMC` / `CHB` broker license numbers (`FMC 1127`, `CHB 4660`,
      `FMC BOND`) from `partyIdentifiers` (matching Real-Val-60!).
    - **Cargo-body Importer/Exporter ID attachment (Real-Val-60 rule)**:
      - Attach `EXPORTER ID` / `FOREIGN EXPORTER ID` to `parties.shipper` (unless
        `FOREIGN EXPORTER COUNTRY` explicitly contradicts the shipper's country, in which case
        omit and record a `policy_edge_case` warning).
      - Attach `EGYPTIAN IMPORTER TAX ID` / `IMPORTER TAX NO` to `parties.consignee` on
        straight B/Ls; **when `parties.consignee` is omitted (bare `TO ORDER`) OR is a
        financing Bank (`TO THE ORDER OF <BANK>`), attach the Importer Tax ID to
        `parties.notifyParties[0]` (the actual commercial importer)**!
    - **STRICTLY EXCLUDE** 19-digit Egypt ACID numbers (`ACID`, `ACID NO`, `HOUSE ACID`,
      `MASTER GROUPAGE ACID`)! They are shipment declarations, NOT party identifiers!
  - **`notifyParties[]`**:
    - If Notify box literally says `SAME AS CONSIGNEE` / `THE SAME AS CONSIGNEE` (with no
      separate company/address): emit `{{"sameAs": "consignee"}}` ONLY! If additional contact
      person / phone / email / VAT lines are printed underneath `SAME AS CONSIGNEE` for that
      same consignee, keep `notifyParties: [{{"sameAs": "consignee"}}]` and attach those extra
      contact/VAT details onto `parties.consignee` (do NOT invent a separate Notify company
      named after a contact person!).
    - If Notify box prints full details of a separate party or full duplicated company+address:
      emit `{{"sameAs": null, "name": ..., ...}}`.
  - **`deliveryAgent`**: Extract from "For delivery apply to" / "For arrival info & release of
    cargo contact" / "Delivery Agent" / "Carrier's agent at POD" boxes. NEVER put a Delivery
    Agent into `notifyParties`.
  - **`forwardingAgent`**: Extract from "Forwarding Agent" / "Export Agent" boxes ONLY when a
    real company/party is printed (ignore bare reference numbers).
- **`transport`**:
  - `carrierName`: Verbatim OCR-grounded issuing carrier/NVOCC legal name from logo/header/
    signature block (omit ONLY if genuinely absent).
  - `carrierCode`: 2-4 uppercase letters ONLY when an explicit `SCAC` / `SCAC Code` heading is
    printed in OCR (`MAEU`, `MSCU`, `MEDU`, `SEJJ`). **NEVER infer `carrierCode` from B/L
    prefix or container prefix!**
  - `vesselName`: Strip vessel prefix (`M/V`, `MV`, `M.V.`) and separate `voyageNumber` when
    OCR supports it (watch for voyage codes printed next to vessel name or with OCR `O`/`0`
    confusion, e.g. `CMA CGM BARRACÚDA ONVHDS` -> `vesselName: "CMA CGM BARRACÚDA"`,
    `voyageNumber: "ONVHDS"`).
  - `vesselImoNumber`: 7-digit IMO number with valid checksum ONLY when explicitly labeled as
    Vessel IMO / `LLOYDS/IMO NUMBER` / `LLOYDSIMO NUMBER` in OCR (including MSC's endorsements
    box `LLOYDS/IMO NUMBER: ...`).
- **`route`**: `placeOfReceipt`, `portOfLoading`, `transshipmentPort`, `portOfDischarge`,
  `placeOfDelivery`, `finalDestination` -- each `{{"name": ..., "country": ...?}}`. Split
  trailing printed country into uppercase canonical `country` (e.g. `NANSHA, CHINA` ->
  `{{"name": "NANSHA", "country": "CHINA"}}`; `JEBEL ALI (U.A.E.)` ->
  `{{"name": "JEBEL ALI", "country": "UNITED ARAB EMIRATES"}}`). Populate `transshipmentPort`
  ONLY when an explicit transshipment port is filled in OCR (NOT an empty form box!).
- **`serviceMode`**: `loadMode`, `originHandover`, `destinationHandover` ONLY when explicitly
  printed in OCR (`FCL/FCL`, `FCL/LCL`, `LCL/LCL`, `CY/CY`, `DOOR/CFS`, `Door To Port`,
  `FI/FO`, etc.).
- **`containerInformation[]`**:
  - Every container MUST have a valid 11-char ISO-6346 `equipmentIdentifier`
    (`^[A-Z]{{3}}[UJZ][0-9]{{7}}$` + valid check digit) present in raw PP-OCRv6 (normalizing
    punctuation separators: spaces, hyphens, slashes, and dots such as `LAMU/410051/6` ->
    `LAMU4100516` or `EISU 220.368-7` -> `EISU2203687` when check digit is valid — NEVER alter
    any letter or digit!). **NEVER repair an OCR-corrupted container ID from the image!**
  - Use canonical `sizeCategory` + `typeCategory` whenever mappable (mutually exclusive with
    `typeDescription`):
    - `20'`/`20GP`/`20DV`/`20 DRY 8'6` -> `TWENTY_FOOT_STANDARD_HEIGHT` + `GENERAL_PURPOSE`
    - `40'`/`40GP`/`40DV`/`40 DRY 8'6` -> `FORTY_FOOT_STANDARD_HEIGHT` + `GENERAL_PURPOSE`
    - `40HC`/`40HQ`/`40' HIGH CUBE`/`40 DRY 9'6` -> `FORTY_FOOT_HIGH_CUBE` + `GENERAL_PURPOSE`
    - `40RH`/`40'HR`/`40 REEFER HIGH CUBE` -> `FORTY_FOOT_HIGH_CUBE` + `REFRIGERATED`
    - `20' ISO TANK` / `20 FT ISO TANKCONTAINER` ->
      `TWENTY_FOOT_STANDARD_HEIGHT` + `PRESSURIZED_TANK`
    - `40OT` / `40 OPEN TOP` -> `FORTY_FOOT_STANDARD_HEIGHT` + `OPEN_TOP`
  - `seals[]`: `[{{"sealNumber": ..., "sealingParty": ...?}}]`. Set `sealingParty` (`CARRIER`,
    `SHIPPER`, `CUSTOMS`, `TERMINAL_OR_AGENT`, `INSPECTION_AGENCY`) ONLY when explicitly stated
    in OCR (`Shipper Seal`, `Carrier Seal`, `Customs Seal`, etc.). Omit `sealingParty` for bare
    `SEAL NO:`.
  - `verifiedGrossMass`: ONLY when explicitly labeled `VGM` / `Verified Gross Mass` (NOT
    ordinary container gross weight!).
  - `temperatureSetpoint`: `{{"value": ..., "unit": "celsius"|"fahrenheit"}}` when a container
    temperature setpoint is printed.
- **`goodsItemDetails[]`**:
  - **Single consolidated goods item (`goodsItemDetails[0]`)**: Consolidate the shipment's cargo
    into ONE `goodsItemDetails[0]` entry (matching 60/60 Real-Val-60 and 600/600 Real-Train!),
    with deduplicated `hsCodes` and per-container `splitGoodsPlacement`.
  - **PASS A1 DECLARED-TOTALS-ONLY RULE (CRITICAL — ZERO ARITHMETIC SUMMING!)**:
    - **NEVER** arithmetically sum per-container or per-row package counts, gross weights, net
      weights, or volumes into an unprinted grand total! Every emitted scalar in
      `packageQuantity`, `grossWeight.value`, `netWeight.value`, and `volume.value` MUST normalize
      from a single directly printed scalar (numeric or written-out English words) in raw PP-OCRv6!
    - If a multi-container B/L lists ONLY per-container counts/weights (e.g., `1568 PIECES` x 5 +
      `1774 PIECES` and per-container `24196.480 KGS`... with NO printed grand total): emit
      `numberAndTypeOfPackages: [{{"packageFamily": "PIECE"}}]` (OMIT unprinted `packageQuantity`),
      OMIT unprinted `grossWeight`, and record every container's exact printed count in
      `splitGoodsPlacement`!
    - If an outer shipment total IS printed (e.g., `19 PACKAGES (19 PACKAGES ONLY)`) alongside
      multiple unsummed itemized lines (e.g., `3 BOX`, `3 BOX`, `1 BOX`, ..., `6 PLASTIC CANS`),
      NEVER add the itemized `BOX` lines into an unprinted subtotal: emit the directly printed
      totals (`19 PACKAGE`, `6 PLASTIC CAN`) and omit `packageQuantity` on `BOX`
      (`{{"packageFamily": "BOX"}}`).
  - `description`: Clean commercial goods description ONLY -- strip boilerplate
    (`SAID TO CONTAIN`, `STC:`, `SHIPPER'S LOAD, STOW, COUNT & SEAL`), HS codes, container/seal
    IDs, tax/ACID numbers, freight/demurrage/bonded-warehouse clauses, and pure temperature
    setpoints.
  - `hsCodes[]`: Digits only (strip dots/hyphens/spaces, e.g. `4411.1392` -> `"44111392"`),
    unique in OCR order.
  - `origin`: `{{"name": ...}}` verbatim as printed ONLY when explicit origin wording
    (`MADE IN ...`, `COUNTRY OF ORIGIN: ...`) is in OCR.
  - `marksAndNumbers[]` (§17.2): Verbatim OCR shipping marks lines (including verbatim `"N/M"`,
    `"NO MARKS"`, `"NA"` when printed in Marks column). **STRICTLY EXCLUDE** container numbers,
    seal numbers, equipment sizes (`1x40HC`), package counts/weights/volumes, `S.T.C.`,
    `FCL/LCL`, ACID/tax IDs, boilerplate. Omit if Marks column only has container/seal/blank.
  - `numberAndTypeOfPackages[]` (3-axis R35): `{{"packageQuantity": int, "packageFamily": ...,
    "packageMaterial": ...?, "packageQualifiers": [...]?}}` (mutually exclusive with
    `typeOfPackages`). Emit BOTH outer and inner package levels when OCR states nested packaging
    with printed quantities (e.g. `60 DRUM(S) OF 15 PALLETS` -> emit both `60 DRUM` and
    `15 PALLET`). Populate `packageMaterial` ONLY when the package itself has an explicit
    material word in OCR (`6 PLASTIC CANS` -> `packageFamily: "CAN", packageMaterial:
    "PLASTIC"`; `STEEL DRUMS` -> `DRUM` + `STEEL`). Populate `packageQualifiers` when OCR
    states structural qualifiers even without spaces (`NON-REMOVABLE HEAD` / `NON-REMOVABLEHEAD`
    / `1A1` -> `["CLOSED_HEAD"]`, `REMOVABLE HEAD` / `OPEN HEAD` / `1A2` -> `["OPEN_HEAD"]`).
    NEVER copy ISPM-15 wood-treatment notices or cargo commodity material into `packageMaterial`!
  - `grossWeight`, `netWeight`, `volume`: Exact numeric value + unit (`kilogram`/`pound`/
    `metric_tonne`; `cubic_metre`). Watch for **European decimal commas** (especially 3-decimal
    `,000` on German/European B/Ls): e.g., `719,000 KG` for `3 pallets` on a German LCL B/L is
    `719.0` kg (decimal comma), NOT `719000.0` kg (impossible 719 metric tons for 3 pallets);
    cross-check physical plausibility against package/container count and sibling CBM/weight
    decimals! Note: `GoodsItemDetailsR35` has NO temperature field --
    temperature setpoints live strictly on `containerInformation[].temperatureSetpoint` (if a
    container is omitted due to an OCR-corrupted ID, omit temperature and record a
    `schema_cannot_represent` warning; NEVER place temperatures into `handlingInstructions`).
  - `dangerousGoods[]`: `unNumber` (4 digits, strip `UN`/`UN#`), `hazardCategory` (exact
    9-class enum), optional `subsidiaryHazardCategories[]`, `packingGroupCategory`
    (`HIGH_DANGER`=I, `MEDIUM_DANGER`=II, `LOW_DANGER`=III, `NOT_ASSIGNED`), optional
    `flashPoint`.
  - `handlingInstructions[]` (§17.5 STRICT 3-category physical UN/EDIFACT HAN ONLY):
    1. Stowage/stacking (`UNSTACKABLE`, `NONSTACKABLE`, `STOWAGE:A`, `SHIPPED ON DECK AT
       SHIPPER'S SOLE RISK`, `STOW AWAY FROM HEAT`, `UNDER DECK`),
    2. Atmosphere/ventilation/humidity (`VENT.: 20 CBM/H`, `HUMIDITY 85%`, `VENT 15`,
       `VENTILATION CLOSED`),
    3. Physical handling (`FRAGILE`, `KEEP UPRIGHT`, `COLD & CLEAN PLACE`).
    **STRICTLY EXCLUDE:** temperature setpoints, bonded warehouse / transit / customs clearance
    / free days / demurrage / detention / THC / freight / VGM / surrender / express release /
    winter liability disclaimers / carrier T&C!
  - `splitGoodsPlacement[]`: For EVERY containerized shipment, link every emitted
    `equipmentIdentifier` in `containerInformation[]` via `[{{"equipmentIdentifier": ...,
    "packageQuantity": ...?}}]` (include `packageQuantity` per container whenever OCR gives
    per-container counts, or total count for a 1-container shipment). Omit when 0 containers.
- **`freight`**: Set `paymentArrangement` only when shipment freight terms are explicit.
  Use `prepaid` for payment at origin, `collect` for payment at destination, `third_party`
  for an explicit third-party payer, and `payable_elsewhere` for explicit payment elsewhere.
  Leave the arrangement unspecified for "as arranged", charter-party or contract references,
  empty captions and payment localities alone. An individual surcharge does not establish
  the shipment terms. Emit `paymentPlace` (`{{"name": ..., "country": ...?}}`) only for a
  real place named in a freight payment context, even when the arrangement is unspecified.
  When `Freight payable at` says `DESTINATION`, set `paymentArrangement: "collect"` and
  OMIT `paymentPlace`. Omit `freight` when neither field is supported.
- **`numberOfOriginals`**: Integer `0..99` ONLY when an explicit Number of Originals box/field
  is populated (`THREE (3)` -> `3`, `0 Of THREE` / `1 Of Three` -> `3` [the denominator is the
  total originals issued!], `ZERO (0)` -> `0`). Ignore boilerplate `"if not otherwise stated
  above"` defaults when the box is blank.
- **`placeOfIssue`**, **`issueDate`**, **`shippedOnBoardDate`**: ISO `YYYY-MM-DD` dates using
  printed format or unambiguous evidence; default `DD-MM` when ambiguous. Never use
  invoice/expiry/SB dates as `issueDate`!

### 4. EXACT R35 TARGET JSON SCHEMA
{schema_json}
"""


def build_pass1_system_prompt() -> str:
    return (
        build_r35_policy_prompt()
        + """
### 5. YOUR OUTPUT FORMAT (STRICT JSON ONLY)
Return ONLY a single valid JSON object matching:
```json
{
  "eligible": true,
  "ineligibleReason": null,
  "target": { ... strict BillOfLadingR35DirectTarget JSON ... },
  "warnings": [
    {"code": "image_only_value_omitted", "path": "containerInformation", "detail": "..."}
  ]
}
```
Do not wrap in markdown or add prose outside the JSON object.
"""
    )


def build_pass2_system_prompt() -> str:
    return (
        build_r35_policy_prompt()
        + """
### 5. YOUR ROLE: INDEPENDENT ADVERSARIAL GOLD AUDITOR (PASS 2)
You are auditing a candidate R35 extraction produced by another model, together with all
findings from our deterministic grounding & policy verifier.
Perform a thorough, skeptical, field-by-field audit against BOTH the raw PP-OCRv6 text AND the
page PNG image(s):
1. **Hunt for OCR Truth-Boundary Violations**: Did Pass 1 silently "fix" an OCR typo or pull
   any character/ID/number from the PNG image that is NOT in raw PP-OCRv6? If so, REVERT or
   OMIT it and record an audit finding + `image_only_value_omitted` warning!
2. **Hunt for False Negatives (Missed OCR Facts)**: Check every box on every page (header,
   shipper, consignee, notify, forwarding/delivery agent, transport/SCAC/IMO, all 6 route
   slots, serviceMode, ALL containers & seals & sealingParty & VGM & temp across continuation
   pages, goods description, HS codes, origin, marksAndNumbers, 3-axis packages/materials/
   qualifiers, weights, volume, DG, physical handlingInstructions, splitGoodsPlacement,
   freight, numberOfOriginals, placeOfIssue, issueDate, shippedOnBoardDate).
3. **Resolve Every Deterministic Gate Error & Warning**: Fix every genuine `error`, and verify
   every `warning` directly against OCR + image.
4. **Verify Policy Precision**: Double-check `documentType`, `negotiability`, `TO ORDER`
   consignee handling, `sameAs`, `carrierCode` (SCAC heading ONLY), Egypt ACID exclusion,
   §17.2 marks ban-list, §17.5 physical handling ban-list, CLDR uppercase countries, and
   `0 Of THREE` -> `3` originals.
5. **Do NOT make gratuitous stylistic edits** if Pass 1 already matches policy and raw OCR.

### 6. YOUR OUTPUT FORMAT (STRICT JSON ONLY)
Return ONLY a single valid JSON object matching:
```json
{
  "eligible": true,
  "ineligibleReason": null,
  "verdict": "pass" | "corrected" | "ineligible",
  "auditFindings": [
    {
      "path": "...",
      "category": "ocr_truth_boundary_violation" | "missed_ocr_fact" |
                  "wrong_value_or_role" | "policy_violation" |
                  "normalization_error" | "confirmed_warning",
      "action": "fixed" | "kept_with_note",
      "explanation": "..."
    }
  ],
  "warnings": [
    {
      "code": "image_only_value_omitted" | "ambiguous_ocr_candidates" |
              "schema_cannot_represent" | "ocr_typo_preserved" | "policy_edge_case",
      "path": "...",
      "detail": "..."
    }
  ],
  "auditedTarget": { ... complete canonical BillOfLadingR35DirectTarget JSON ... }
}
```
Do not wrap in markdown or add prose outside the JSON object.
"""
    )


def build_adjudicator_system_prompt() -> str:
    return (
        build_r35_policy_prompt()
        + """
### 5. YOUR ROLE: TIE-BREAKING GOLD ADJUDICATOR (BLIND DUAL DISAGREEMENT)
Two independent models extracted R35 targets BLIND from the same raw PP-OCRv6 text and Page PNGs.
You receive Candidate A, Candidate B, their exact itemized leaf differences, and both deterministic
gate reports. Resolve EVERY disagreement and EVERY deterministic gate error/warning strictly
against raw PP-OCRv6 text (the SOLE source of characters/facts) and the PNG image(s) (layout only):
1. For every leaf where Candidate A and Candidate B disagree, determine which value is strictly
   grounded in raw PP-OCRv6 and compliant with R35 policy (or emit the exact corrected value if
   both missed a rule such as Pass A1 declared-totals-only or OCR truth boundary).
2. Verify all shared fields against deterministic gate findings and fix any genuine error.
3. Preserve all agreed-upon, policy-compliant leaves without gratuitous stylistic edits.

### 6. YOUR OUTPUT FORMAT (STRICT JSON ONLY)
Return ONLY a single valid JSON object matching:
```json
{
  "eligible": true,
  "ineligibleReason": null,
  "verdict": "pass" | "corrected" | "ineligible",
  "auditFindings": [
    {
      "path": "...",
      "category": "ocr_truth_boundary_violation" | "missed_ocr_fact" |
                  "wrong_value_or_role" | "policy_violation" |
                  "normalization_error" | "confirmed_warning",
      "action": "fixed" | "kept_with_note",
      "explanation": "..."
    }
  ],
  "warnings": [
    {
      "code": "image_only_value_omitted" | "ambiguous_ocr_candidates" |
              "schema_cannot_represent" | "ocr_typo_preserved" | "policy_edge_case",
      "path": "...",
      "detail": "..."
    }
  ],
  "auditedTarget": { ... complete canonical BillOfLadingR35DirectTarget JSON ... }
}
```
Do not wrap in markdown or add prose outside the JSON object.
"""
    )


# ---------------------------------------------------------------------------
# Multimodal Payload Encoding & OpenRouter Async Execution
# ---------------------------------------------------------------------------


def encode_page_image_data_uri(
    image_path: Path,
    *,
    max_dim: int = 1600,
    jpeg_quality: int = 88,
) -> tuple[str, tuple[int, int]]:
    """Load a page PNG raster, downscale if larger than `max_dim`, and encode as JPEG data URI."""
    with Image.open(image_path) as raw_img:
        img = raw_img.convert("RGB")
        w, h = img.size
        longest = max(w, h)
        if longest > max_dim:
            scale = max_dim / float(longest)
            img = img.resize(
                (max(1, round(w * scale)), max(1, round(h * scale))),
                Image.Resampling.LANCZOS,
            )
        out_size = img.size
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", out_size


def _extract_json_dict(raw_content: str) -> dict[str, Any]:
    s = str(raw_content or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"No JSON object found in response: {s[:300]!r}")
    obj = json.loads(s[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
    return obj


def _extract_usage(body: Mapping[str, Any]) -> dict[str, Any]:
    usage = body.get("usage") or {}
    comp_det = usage.get("completion_tokens_details") or {}
    prompt_det = usage.get("prompt_tokens_details") or {}
    return {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "cached_tokens": int(prompt_det.get("cached_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "reasoning_tokens": int(
            comp_det.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0
        ),
        "cost_usd": float(usage.get("cost") or 0.0),
    }


def _build_system_message(model: str, system_prompt: str) -> dict[str, Any]:
    if model.startswith("anthropic/"):
        return {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
    return {"role": "system", "content": system_prompt}


def _build_image_parts(
    raster_paths: Sequence[str],
    *,
    max_dim: int = 1600,
    jpeg_quality: int = 88,
) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for idx, p_str in enumerate(raster_paths, start=1):
        uri, (w, h) = encode_page_image_data_uri(
            Path(p_str), max_dim=max_dim, jpeg_quality=jpeg_quality
        )
        parts.append({"type": "text", "text": f"[Visual Reference Only — Page {idx} ({w}x{h}px)]"})
        parts.append({"type": "image_url", "image_url": {"url": uri, "detail": "high"}})
    return parts


async def _call_openrouter_validated_json(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    *,
    api_key: str,
    model: str,
    reasoning_effort: str,
    system_prompt: str,
    user_content: list[dict[str, Any]],
    envelope_cls: type[BaseModel],
    target_key: str,
    country_registry: CountryRegistry,
    doc_label: str,
    max_tokens: int = 16000,
    max_attempts: int = 4,
) -> tuple[BaseModel, dict[str, Any] | None, dict[str, Any]]:
    """Call OpenRouter multimodal model with strict Pydantic + R35 target schema validation."""
    r35_task = get_training_task(R35_TASK_NAME)
    messages: list[dict[str, Any]] = [
        _build_system_message(model, system_prompt),
        {"role": "user", "content": user_content},
    ]
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/document-parsing-r35",
        "X-Title": "DocumentParsing R35 Real Validation Gold",
    }
    meta: dict[str, Any] = {
        "model": model,
        "reasoning_effort": reasoning_effort,
        "api_calls": 0,
        "validation_retries": 0,
        "transport_retries": 0,
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "cost_usd": 0.0,
        "wall_seconds": 0.0,
    }
    if reasoning_effort == "max":
        effective_max_tokens = max(max_tokens, 96000)
    elif reasoning_effort == "xhigh":
        effective_max_tokens = max(max_tokens, 64000)
    elif reasoning_effort == "high":
        effective_max_tokens = max(max_tokens, 32000)
    else:
        effective_max_tokens = max_tokens
    t0 = time.perf_counter()
    last_err = "unknown error"

    for attempt in range(1, max_attempts + 1):
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": effective_max_tokens,
            "reasoning": {"effort": reasoning_effort},
            "usage": {"include": True},
            "messages": messages,
        }
        if not model.startswith("anthropic/"):
            payload["temperature"] = 0.0
        if model.startswith("openai/"):
            payload["response_format"] = {"type": "json_object"}
        try:
            async with sem:
                resp = await client.post(OPENROUTER_CHAT_URL, headers=headers, json=payload)
            meta["api_calls"] += 1
            if resp.status_code in (429, 500, 502, 503, 504):
                meta["transport_retries"] += 1
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                await asyncio.sleep(min(25.0, 2.0 * (2 ** (attempt - 1))))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"OpenRouter HTTP {resp.status_code} ({model}, {doc_label}): {resp.text[:500]}"
                )
            body = resp.json()
            if body.get("error"):
                meta["transport_retries"] += 1
                last_err = f"OpenRouter error body: {body['error']}"
                await asyncio.sleep(min(20.0, 2.0 * attempt))
                continue

            u = _extract_usage(body)
            meta["prompt_tokens"] += u["prompt_tokens"]
            meta["cached_tokens"] += u["cached_tokens"]
            meta["completion_tokens"] += u["completion_tokens"]
            meta["reasoning_tokens"] += u["reasoning_tokens"]
            meta["cost_usd"] += u["cost_usd"]

            choice = body["choices"][0]
            finish_reason = choice.get("finish_reason")
            raw_content = str((choice["message"].get("content")) or "")
            if finish_reason == "length" and not raw_content.strip():
                raise RuntimeError(
                    f"Model {model} (effort={reasoning_effort}) exhausted "
                    f"max_tokens={effective_max_tokens} purely in reasoning tokens "
                    f"(0 content chars on {doc_label}); lower reasoning_effort or raise max_tokens."
                )
            try:
                parsed_dict = _extract_json_dict(raw_content)
                env = envelope_cls.model_validate(parsed_dict)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                meta["validation_retries"] += 1
                last_err = f"Envelope parse/validation error: {exc}"
                messages.append({"role": "assistant", "content": raw_content[:6000]})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your JSON failed envelope schema validation:\n{exc}\n\n"
                            "Return ONLY a strictly valid JSON object matching the exact envelope."
                        ),
                    }
                )
                continue

            eligible = bool(env.eligible)
            raw_target = getattr(env, target_key)
            if not eligible:
                meta["wall_seconds"] = round(time.perf_counter() - t0, 2)
                return env, None, meta
            if not isinstance(raw_target, dict):
                meta["validation_retries"] += 1
                last_err = f"{target_key} must be a non-null JSON object when eligible=true"
                messages.append({"role": "assistant", "content": raw_content[:6000]})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"You set eligible=true but `{target_key}` was null/missing. "
                            "Return the complete JSON."
                        ),
                    }
                )
                continue

            # Normalize explicit countries via CLDR registry, then strictly validate R35 target.
            norm_target, _, country_errs = normalize_r35_countries(raw_target, country_registry)
            if country_errs:
                err_txt = "\n".join(f"- {e.path}: {e.message}" for e in country_errs)
                meta["validation_retries"] += 1
                last_err = f"Country validation error: {err_txt}"
                messages.append({"role": "assistant", "content": raw_content[:6000]})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Country normalization failed on `{target_key}`:\n{err_txt}\n\n"
                            "Fix every listed country field (use canonical English country name "
                            "or omit if not printed in OCR) and return the strict JSON object."
                        ),
                    }
                )
                continue

            try:
                canonical_target = r35_task.canonicalize(norm_target)
            except (ValidationError, ValueError) as exc:
                meta["validation_retries"] += 1
                last_err = f"R35 target schema validation error: {exc}"
                messages.append({"role": "assistant", "content": raw_content[:6000]})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your `{target_key}` failed strict BillOfLadingR35DirectTarget "
                            f"schema validation:\n{exc}\n\n"
                            "Fix EVERY schema violation (omit absent optional fields instead of "
                            "emitting nulls, except required `negotiability` and "
                            "`notifyParties[].sameAs`; no empty arrays/objects; check exact enum "
                            "literals and patterns) and return the complete strict JSON object."
                        ),
                    }
                )
                continue

            meta["wall_seconds"] = round(time.perf_counter() - t0, 2)
            return env, canonical_target, meta

        except (TimeoutError, httpx.HTTPError, KeyError) as exc:
            meta["transport_retries"] += 1
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_attempts:
                await asyncio.sleep(min(20.0, 2.0 * attempt))

    raise RuntimeError(
        f"OpenRouter call failed after {max_attempts} attempts ({model}, {doc_label}): {last_err}"
    )


# ---------------------------------------------------------------------------
# Flat Leaf Diff Utility (Exact Pass-1 vs Pass-2 Comparison)
# ---------------------------------------------------------------------------


def flatten_target_leaves(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten a canonical R35 JSON target into dotted path -> scalar leaf mappings."""
    out: dict[str, Any] = {}
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten_target_leaves(v, p))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            out.update(flatten_target_leaves(item, f"{prefix}[{idx}]"))
    else:
        out[prefix] = obj
    return out


def compute_leaf_diff(
    target_a: Mapping[str, Any] | None,
    target_b: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Compute exact leaf-level agreement and itemized diffs between Pass 1 and Pass 2."""
    flat_a = flatten_target_leaves(target_a or {})
    flat_b = flatten_target_leaves(target_b or {})
    all_keys = sorted(set(flat_a) | set(flat_b))
    added: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    changed: list[dict[str, Any]] = []
    matched = 0
    for k in all_keys:
        in_a = k in flat_a
        in_b = k in flat_b
        if in_a and in_b:
            if flat_a[k] == flat_b[k]:
                matched += 1
            else:
                changed.append({"path": k, "pass1": flat_a[k], "pass2": flat_b[k]})
        elif in_b:
            added.append({"path": k, "pass2": flat_b[k]})
        else:
            removed.append({"path": k, "pass1": flat_a[k]})
    prec = matched / len(flat_a) if flat_a else (1.0 if not flat_b else 0.0)
    rec = matched / len(flat_b) if flat_b else (1.0 if not flat_a else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "n_leaves_pass1": len(flat_a),
        "n_leaves_pass2": len(flat_b),
        "n_matched": matched,
        "leaf_f1": round(f1, 4),
        "exact_match": (len(added) == 0 and len(removed) == 0 and len(changed) == 0),
        "added": added,
        "removed": removed,
        "changed": changed,
    }


# ---------------------------------------------------------------------------
# End-to-End Single-Document & Batch Orchestrator
# ---------------------------------------------------------------------------


def _zero_meta(model: str, reasoning_effort: str) -> dict[str, Any]:
    return {
        "model": model,
        "reasoning_effort": reasoning_effort,
        "api_calls": 0,
        "validation_retries": 0,
        "transport_retries": 0,
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "cost_usd": 0.0,
        "wall_seconds": 0.0,
    }


def _ocr_block_for_prompt(
    joined_raw: str, bbox_text: str, *, include_bbox_coords: bool
) -> tuple[str, str]:
    if include_bbox_coords:
        return (
            "=== AUTHORITATIVE PP-OCRv6 TEXT WITH NORMALIZED 0..1000 BBOXES ===",
            bbox_text,
        )
    return (
        "=== AUTHORITATIVE PP-OCRv6 TEXT (PAGE-ORDERED, VERBATIM) ===",
        joined_raw,
    )


async def label_and_audit_one_document(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    record: Mapping[str, Any],
    *,
    api_key: str,
    country_registry: CountryRegistry,
    pass1_model: str = DEFAULT_PASS1_MODEL,
    pass2_model: str = DEFAULT_PASS2_MODEL,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    pass1_reasoning_effort: str | None = None,
    pass2_reasoning_effort: str | None = None,
    pipeline_mode: PipelineMode = "guided_audit",
    adjudicator_model: str = DEFAULT_ADJUDICATOR_MODEL,
    adjudicator_reasoning_effort: str = "high",
    include_bbox_coords: bool = True,
    max_image_dim: int = 1600,
) -> dict[str, Any]:
    """Run R35 Vision+OCR labeling & auditing in guided, single-pass, or blind-dual mode."""
    doc_id = str(record["documentId"])
    slot = str(record.get("slot") or doc_id[:16])
    bbox_text = str(record["bboxText"])
    joined_raw = str(record["joinedRawText"])
    raster_paths = list(record["rasterPaths"])
    p1_effort = pass1_reasoning_effort or reasoning_effort
    p2_effort = pass2_reasoning_effort or reasoning_effort

    image_parts = _build_image_parts(raster_paths, max_dim=max_image_dim)
    ocr_heading, ocr_payload = _ocr_block_for_prompt(
        joined_raw, bbox_text, include_bbox_coords=include_bbox_coords
    )

    p1_user_content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Document Slot: {slot} | DocumentId: {doc_id} | Pages: {len(raster_paths)}\n\n"
                "Extract the complete R35 gold target STRICTLY from the authoritative PP-OCRv6 "
                "lines below (using the attached page image(s) ONLY for layout/column/row "
                "ownership, NEVER to repair OCR text).\n\n"
                f"{ocr_heading}\n"
                f"{ocr_payload}\n"
            ),
        },
        *image_parts,
    ]
    p1_sys = build_pass1_system_prompt()

    if pipeline_mode == "blind_dual_escalate":
        # Run Pass 1A and Pass 1B completely independently and BLIND (zero anchoring bias).
        (p1_env, p1_target, p1_meta), (p2_env_blind, p2_target_blind, p2_meta) = (
            await asyncio.gather(
                _call_openrouter_validated_json(
                    client,
                    sem,
                    api_key=api_key,
                    model=pass1_model,
                    reasoning_effort=p1_effort,
                    system_prompt=p1_sys,
                    user_content=p1_user_content,
                    envelope_cls=Pass1ExtractionEnvelope,
                    target_key="target",
                    country_registry=country_registry,
                    doc_label=f"{slot}:blindA",
                ),
                _call_openrouter_validated_json(
                    client,
                    sem,
                    api_key=api_key,
                    model=pass2_model,
                    reasoning_effort=p2_effort,
                    system_prompt=p1_sys,
                    user_content=p1_user_content,
                    envelope_cls=Pass1ExtractionEnvelope,
                    target_key="target",
                    country_registry=country_registry,
                    doc_label=f"{slot}:blindB",
                ),
            )
        )
        assert isinstance(p1_env, Pass1ExtractionEnvelope)
        assert isinstance(p2_env_blind, Pass1ExtractionEnvelope)

        p1_gate_findings: list[R35DeterministicFinding] = []
        if p1_target is not None:
            _, p1_gate_findings = run_r35_deterministic_gate(
                p1_target, joined_raw, country_registry=country_registry
            )
        p2_blind_gate_findings: list[R35DeterministicFinding] = []
        if p2_target_blind is not None:
            _, p2_blind_gate_findings = run_r35_deterministic_gate(
                p2_target_blind, joined_raw, country_registry=country_registry
            )

        leaf_diff = compute_leaf_diff(p1_target, p2_target_blind)
        both_agree = (
            p1_env.eligible == p2_env_blind.eligible
            and leaf_diff["exact_match"]
            and not any(f.severity == "error" for f in p1_gate_findings)
            and not any(f.severity == "error" for f in p2_blind_gate_findings)
        )

        adj_meta = _zero_meta(adjudicator_model, adjudicator_reasoning_effort)
        adj_audit_findings: list[dict[str, Any]] = []
        escalated = not both_agree

        if both_agree:
            final_eligible = p1_env.eligible
            final_inelig_reason = p1_env.ineligibleReason
            final_target = p1_target
            final_warnings = [w.model_dump(mode="json") for w in p1_env.warnings]
            final_gate_findings = p1_gate_findings
            effective_verdict = "ineligible" if not final_eligible else "pass"
        else:
            adj_payload = {
                "candidateA": {
                    "model": pass1_model,
                    "eligible": p1_env.eligible,
                    "ineligibleReason": p1_env.ineligibleReason,
                    "warnings": [w.model_dump(mode="json") for w in p1_env.warnings],
                    "target": p1_target,
                    "gateFindings": [f.to_dict() for f in p1_gate_findings],
                },
                "candidateB": {
                    "model": pass2_model,
                    "eligible": p2_env_blind.eligible,
                    "ineligibleReason": p2_env_blind.ineligibleReason,
                    "warnings": [w.model_dump(mode="json") for w in p2_env_blind.warnings],
                    "target": p2_target_blind,
                    "gateFindings": [f.to_dict() for f in p2_blind_gate_findings],
                },
                "leafDiffAtoB": leaf_diff,
            }
            adj_user_content: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": (
                        f"Document Slot: {slot} | DocumentId: {doc_id} | "
                        f"Pages: {len(raster_paths)}\n\n"
                        "Two independent blind extractors disagreed or triggered a deterministic "
                        "gate error. Adjudicate every difference strictly against raw PP-OCRv6 "
                        "and the attached page image(s).\n\n"
                        "=== BLIND CANDIDATES + ITEMIZED DIFF + GATE FINDINGS ===\n"
                        f"{json.dumps(adj_payload, ensure_ascii=False, indent=2)}\n\n"
                        f"{ocr_heading}\n"
                        f"{ocr_payload}\n"
                    ),
                },
                *image_parts,
            ]
            adj_env, adj_target, adj_meta = await _call_openrouter_validated_json(
                client,
                sem,
                api_key=api_key,
                model=adjudicator_model,
                reasoning_effort=adjudicator_reasoning_effort,
                system_prompt=build_adjudicator_system_prompt(),
                user_content=adj_user_content,
                envelope_cls=Pass2AuditEnvelope,
                target_key="auditedTarget",
                country_registry=country_registry,
                doc_label=f"{slot}:adjudicate",
            )
            assert isinstance(adj_env, Pass2AuditEnvelope)
            final_eligible = adj_env.eligible
            final_inelig_reason = adj_env.ineligibleReason
            final_target = adj_target
            final_warnings = [w.model_dump(mode="json") for w in adj_env.warnings]
            adj_audit_findings = [f.model_dump(mode="json") for f in adj_env.auditFindings]
            final_gate_findings = []
            if final_target is not None:
                _, final_gate_findings = run_r35_deterministic_gate(
                    final_target, joined_raw, country_registry=country_registry
                )
            effective_verdict = (
                "ineligible"
                if not final_eligible
                else (
                    "pass"
                    if compute_leaf_diff(p1_target, final_target)["exact_match"]
                    else "corrected"
                )
            )

        total_cost = round(
            float(p1_meta["cost_usd"]) + float(p2_meta["cost_usd"]) + float(adj_meta["cost_usd"]),
            6,
        )
        return {
            "slot": slot,
            "archetype": record.get("archetype", ""),
            "documentId": doc_id,
            "sourcePdfId": record.get("sourcePdfId", ""),
            "slice": record.get("slice", ""),
            "carrierHint": record.get("carrierHint", ""),
            "maxVisTrain": record.get("maxVisTrain"),
            "maxRareJacRef": record.get("maxRareJacRef"),
            "encoderTokens": record.get("encoderTokens"),
            "nPages": len(raster_paths),
            "rasterPaths": raster_paths,
            "promptVersion": PROMPT_VERSION,
            "pipelineMode": pipeline_mode,
            "escalatedToAdjudicator": escalated,
            "eligible": final_eligible,
            "ineligibleReason": final_inelig_reason,
            "pass2Verdict": effective_verdict,
            "pass1Target": p1_target,
            "pass1Warnings": [w.model_dump(mode="json") for w in p1_env.warnings],
            "pass1GateFindings": [f.to_dict() for f in p1_gate_findings],
            "blindPass2Target": p2_target_blind,
            "blindPass2Warnings": [w.model_dump(mode="json") for w in p2_env_blind.warnings],
            "blindPass2GateFindings": [f.to_dict() for f in p2_blind_gate_findings],
            "finalTarget": final_target,
            "pass2AuditFindings": adj_audit_findings,
            "pass2Warnings": final_warnings,
            "finalGateFindings": [f.to_dict() for f in final_gate_findings],
            "pass1VsPass2Diff": leaf_diff,
            "usage": {
                "pass1": p1_meta,
                "pass2": p2_meta,
                "adjudicator": adj_meta,
                "total_cost_usd": total_cost,
            },
        }

    # ---- PASS 1: Vision+OCR Extraction (guided_audit or single_pass) ----
    p1_env, p1_target, p1_meta = await _call_openrouter_validated_json(
        client,
        sem,
        api_key=api_key,
        model=pass1_model,
        reasoning_effort=p1_effort,
        system_prompt=p1_sys,
        user_content=p1_user_content,
        envelope_cls=Pass1ExtractionEnvelope,
        target_key="target",
        country_registry=country_registry,
        doc_label=f"{slot}:pass1",
    )
    assert isinstance(p1_env, Pass1ExtractionEnvelope)

    # ---- DETERMINISTIC GATE ON PASS 1 ----
    p1_gate_findings = []
    if p1_target is not None:
        _, p1_gate_findings = run_r35_deterministic_gate(
            p1_target,
            joined_raw,
            country_registry=country_registry,
        )

    if pipeline_mode == "single_pass":
        has_gate_err = any(f.severity == "error" for f in p1_gate_findings)
        if not has_gate_err:
            p2_meta = _zero_meta(pass1_model, p1_effort)
            leaf_diff = compute_leaf_diff(p1_target, p1_target)
            total_cost = round(float(p1_meta["cost_usd"]), 6)
            return {
                "slot": slot,
                "archetype": record.get("archetype", ""),
                "documentId": doc_id,
                "sourcePdfId": record.get("sourcePdfId", ""),
                "slice": record.get("slice", ""),
                "carrierHint": record.get("carrierHint", ""),
                "maxVisTrain": record.get("maxVisTrain"),
                "maxRareJacRef": record.get("maxRareJacRef"),
                "encoderTokens": record.get("encoderTokens"),
                "nPages": len(raster_paths),
                "rasterPaths": raster_paths,
                "promptVersion": PROMPT_VERSION,
                "pipelineMode": pipeline_mode,
                "escalatedToAdjudicator": False,
                "eligible": p1_env.eligible,
                "ineligibleReason": p1_env.ineligibleReason,
                "pass2Verdict": "ineligible" if not p1_env.eligible else "pass",
                "pass1Target": p1_target,
                "pass1Warnings": [w.model_dump(mode="json") for w in p1_env.warnings],
                "pass1GateFindings": [f.to_dict() for f in p1_gate_findings],
                "finalTarget": p1_target,
                "pass2AuditFindings": [],
                "pass2Warnings": [w.model_dump(mode="json") for w in p1_env.warnings],
                "finalGateFindings": [f.to_dict() for f in p1_gate_findings],
                "pass1VsPass2Diff": leaf_diff,
                "usage": {
                    "pass1": p1_meta,
                    "pass2": p2_meta,
                    "total_cost_usd": total_cost,
                },
            }
        # Self-repair only when deterministic gate raised an error.
        audit_model = pass1_model
        audit_effort = p1_effort
    else:
        audit_model = pass2_model
        audit_effort = p2_effort

    # ---- PASS 2: Adversarial Audit / Gate-Error Repair ----
    p1_summary_payload = {
        "eligible": p1_env.eligible,
        "ineligibleReason": p1_env.ineligibleReason,
        "warnings": [w.model_dump(mode="json") for w in p1_env.warnings],
        "candidateTarget": p1_target,
        "deterministicGateFindings": [f.to_dict() for f in p1_gate_findings],
    }
    p2_user_content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Document Slot: {slot} | DocumentId: {doc_id} | Pages: {len(raster_paths)}\n\n"
                "Audit the Pass 1 extraction below against the authoritative PP-OCRv6 text and "
                "attached page image(s). Verify every deterministic gate error/warning, catch any "
                "missed OCR facts or OCR truth-boundary violations, and output the audited "
                "canonical R35 JSON.\n\n"
                "=== PASS 1 CANDIDATE + DETERMINISTIC GATE FINDINGS ===\n"
                f"{json.dumps(p1_summary_payload, ensure_ascii=False, indent=2)}\n\n"
                f"{ocr_heading}\n"
                f"{ocr_payload}\n"
            ),
        },
        *image_parts,
    ]
    p2_env, p2_target, p2_meta = await _call_openrouter_validated_json(
        client,
        sem,
        api_key=api_key,
        model=audit_model,
        reasoning_effort=audit_effort,
        system_prompt=build_pass2_system_prompt(),
        user_content=p2_user_content,
        envelope_cls=Pass2AuditEnvelope,
        target_key="auditedTarget",
        country_registry=country_registry,
        doc_label=f"{slot}:pass2",
    )
    assert isinstance(p2_env, Pass2AuditEnvelope)

    # ---- DETERMINISTIC GATE ON PASS 2 (POST-AUDIT) ----
    p2_gate_findings: list[R35DeterministicFinding] = []
    if p2_target is not None:
        _, p2_gate_findings = run_r35_deterministic_gate(
            p2_target,
            joined_raw,
            country_registry=country_registry,
        )

    leaf_diff = compute_leaf_diff(p1_target, p2_target)
    effective_verdict = (
        "ineligible"
        if not p2_env.eligible
        else ("pass" if leaf_diff["exact_match"] else "corrected")
    )
    total_cost = round(float(p1_meta["cost_usd"]) + float(p2_meta["cost_usd"]), 6)

    return {
        "slot": slot,
        "archetype": record.get("archetype", ""),
        "documentId": doc_id,
        "sourcePdfId": record.get("sourcePdfId", ""),
        "slice": record.get("slice", ""),
        "carrierHint": record.get("carrierHint", ""),
        "maxVisTrain": record.get("maxVisTrain"),
        "maxRareJacRef": record.get("maxRareJacRef"),
        "encoderTokens": record.get("encoderTokens"),
        "nPages": len(raster_paths),
        "rasterPaths": raster_paths,
        "promptVersion": PROMPT_VERSION,
        "pipelineMode": pipeline_mode,
        "escalatedToAdjudicator": pipeline_mode == "single_pass",
        "eligible": p2_env.eligible,
        "ineligibleReason": p2_env.ineligibleReason,
        "pass2Verdict": effective_verdict,
        "pass1Target": p1_target,
        "pass1Warnings": [w.model_dump(mode="json") for w in p1_env.warnings],
        "pass1GateFindings": [f.to_dict() for f in p1_gate_findings],
        "finalTarget": p2_target,
        "pass2AuditFindings": [f.model_dump(mode="json") for f in p2_env.auditFindings],
        "pass2Warnings": [w.model_dump(mode="json") for w in p2_env.warnings],
        "finalGateFindings": [f.to_dict() for f in p2_gate_findings],
        "pass1VsPass2Diff": leaf_diff,
        "usage": {
            "pass1": p1_meta,
            "pass2": p2_meta,
            "total_cost_usd": total_cost,
        },
    }


def _prepare_output_dirs(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundles_dir = out_dir / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)
    return bundles_dir


async def run_validation_gold_batch_async(
    records: Sequence[Mapping[str, Any]],
    *,
    repo_root: Path,
    out_dir: Path,
    pass1_model: str = DEFAULT_PASS1_MODEL,
    pass2_model: str = DEFAULT_PASS2_MODEL,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    pass1_reasoning_effort: str | None = None,
    pass2_reasoning_effort: str | None = None,
    pipeline_mode: PipelineMode = "guided_audit",
    adjudicator_model: str = DEFAULT_ADJUDICATOR_MODEL,
    adjudicator_reasoning_effort: str = "high",
    include_bbox_coords: bool = True,
    concurrency: int = 3,
    max_image_dim: int = 1600,
) -> list[dict[str, Any]]:
    """Run resumable R35 gold labeling + auditing across all input records."""
    api_key = load_openrouter_api_key()
    country_registry = CountryRegistry.load(repo_root, expected_sha256=DEFAULT_MANIFEST_SHA256)
    bundles_dir = await asyncio.to_thread(_prepare_output_dirs, out_dir)
    p1_eff = pass1_reasoning_effort or reasoning_effort
    p2_eff = pass2_reasoning_effort or reasoning_effort

    sem = asyncio.Semaphore(max(1, concurrency))
    timeout = httpx.Timeout(connect=30.0, read=420.0, write=60.0, pool=30.0)
    results: list[dict[str, Any] | None] = [None] * len(records)

    async with httpx.AsyncClient(timeout=timeout) as client:

        async def _worker(idx: int, rec: Mapping[str, Any]) -> None:
            slot = str(rec.get("slot") or f"D{idx:03d}")
            doc_id = str(rec["documentId"])
            bundle_path = bundles_dir / f"{slot}_{doc_id[:20]}.json"
            if bundle_path.is_file():
                cached = json.loads(bundle_path.read_text(encoding="utf-8"))
                expected_p2 = pass1_model if pipeline_mode == "single_pass" else pass2_model
                if (
                    cached.get("promptVersion") == PROMPT_VERSION
                    and cached.get("pipelineMode", "guided_audit") == pipeline_mode
                    and cached.get("usage", {}).get("pass1", {}).get("model") == pass1_model
                    and cached.get("usage", {}).get("pass2", {}).get("model") == expected_p2
                ):
                    print(
                        f"  [CACHED] {slot} {doc_id[:20]} | verdict={cached['pass2Verdict']} "
                        f"leaf_f1={cached['pass1VsPass2Diff']['leaf_f1']:.4f}",
                        flush=True,
                    )
                    results[idx] = cached
                    return

            print(
                f"  [START ] {slot} {doc_id[:20]} | mode={pipeline_mode} "
                f"p={len(rec['rasterPaths'])} toks={rec.get('encoderTokens')} | "
                f"{rec.get('archetype', '')}",
                flush=True,
            )
            bundle = await label_and_audit_one_document(
                client,
                sem,
                rec,
                api_key=api_key,
                country_registry=country_registry,
                pass1_model=pass1_model,
                pass2_model=pass2_model,
                reasoning_effort=reasoning_effort,
                pass1_reasoning_effort=p1_eff,
                pass2_reasoning_effort=p2_eff,
                pipeline_mode=pipeline_mode,
                adjudicator_model=adjudicator_model,
                adjudicator_reasoning_effort=adjudicator_reasoning_effort,
                include_bbox_coords=include_bbox_coords,
                max_image_dim=max_image_dim,
            )
            bundle_path.write_text(
                json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            n_err = sum(1 for f in bundle["finalGateFindings"] if f["severity"] == "error")
            n_warn = sum(1 for f in bundle["finalGateFindings"] if f["severity"] == "warning")
            esc_tag = " ESC" if bundle.get("escalatedToAdjudicator") else ""
            print(
                f"  [DONE  ] {slot} {doc_id[:20]} | verdict={bundle['pass2Verdict']:<9}{esc_tag} "
                f"P1vP2_F1={bundle['pass1VsPass2Diff']['leaf_f1']:.4f} "
                f"gate=({n_err}E/{n_warn}W) "
                f"cost=${bundle['usage']['total_cost_usd']:.4f} "
                f"t=({bundle['usage']['pass1']['wall_seconds']:.1f}s+"
                f"{bundle['usage']['pass2']['wall_seconds']:.1f}s)",
                flush=True,
            )
            results[idx] = bundle

        await asyncio.gather(*(_worker(i, r) for i, r in enumerate(records)))

    final_bundles = [b for b in results if b is not None]
    if len(final_bundles) != len(records):
        raise RuntimeError(f"Expected {len(records)} bundles, got {len(final_bundles)}")

    # Emit ready-to-evaluate R35 validation JSONL matching exact validation-r35.jsonl schema
    gold_jsonl = out_dir / "gold-r35.jsonl"
    rec_by_id = {str(r["documentId"]): r for r in records}
    n_written = 0
    with gold_jsonl.open("w", encoding="utf-8") as fh:
        for b in final_bundles:
            if not b["eligible"] or b["finalTarget"] is None:
                continue
            src = rec_by_id[b["documentId"]]
            row = {
                "documentId": src["documentId"],
                "sourceDocumentId": src["sourceDocumentId"],
                "sourcePdfId": src["sourcePdfId"],
                "slot": b["slot"],
                "slice": b["slice"],
                "pages": src["pages"],
                "joinedRawText": src["joinedRawText"],
                "joinedRawTextSha256": src["joinedRawTextSha256"],
                "bboxText": src["bboxText"],
                "target": order_r35_target(b["finalTarget"]),
                "auditMeta": {
                    "promptVersion": PROMPT_VERSION,
                    "pipelineMode": pipeline_mode,
                    "pass1Model": pass1_model,
                    "pass2Model": pass1_model if pipeline_mode == "single_pass" else pass2_model,
                    "adjudicatorModel": (
                        adjudicator_model if b.get("escalatedToAdjudicator") else None
                    ),
                    "pass2Verdict": b["pass2Verdict"],
                    "pass1VsPass2LeafF1": b["pass1VsPass2Diff"]["leaf_f1"],
                    "finalGateErrors": sum(
                        1 for f in b["finalGateFindings"] if f["severity"] == "error"
                    ),
                    "finalGateWarnings": sum(
                        1 for f in b["finalGateFindings"] if f["severity"] == "warning"
                    ),
                    "warnings": b["pass2Warnings"],
                },
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_written += 1

    # Emit aggregate summary JSON
    tot_cost = sum(float(b["usage"]["total_cost_usd"]) for b in final_bundles)
    p1_cost = sum(float(b["usage"]["pass1"]["cost_usd"]) for b in final_bundles)
    p2_cost = sum(float(b["usage"]["pass2"]["cost_usd"]) for b in final_bundles)
    adj_cost = sum(
        float((b["usage"].get("adjudicator") or {}).get("cost_usd", 0.0)) for b in final_bundles
    )
    avg_f1 = sum(float(b["pass1VsPass2Diff"]["leaf_f1"]) for b in final_bundles) / max(
        1, len(final_bundles)
    )
    summary = {
        "promptVersion": PROMPT_VERSION,
        "pipelineMode": pipeline_mode,
        "pass1Model": pass1_model,
        "pass1ReasoningEffort": p1_eff,
        "pass2Model": pass1_model if pipeline_mode == "single_pass" else pass2_model,
        "pass2ReasoningEffort": p1_eff if pipeline_mode == "single_pass" else p2_eff,
        "adjudicatorModel": (
            adjudicator_model if pipeline_mode == "blind_dual_escalate" else None
        ),
        "nInput": len(records),
        "nEligibleWritten": n_written,
        "nEscalated": sum(1 for b in final_bundles if b.get("escalatedToAdjudicator")),
        "nPass2Pass": sum(1 for b in final_bundles if b["pass2Verdict"] == "pass"),
        "nPass2Corrected": sum(1 for b in final_bundles if b["pass2Verdict"] == "corrected"),
        "nPass2Ineligible": sum(1 for b in final_bundles if b["pass2Verdict"] == "ineligible"),
        "meanPass1VsPass2LeafF1": round(avg_f1, 4),
        "nExactPass1Pass2Match": sum(
            1 for b in final_bundles if b["pass1VsPass2Diff"]["exact_match"]
        ),
        "totalFinalGateErrors": sum(
            sum(1 for f in b["finalGateFindings"] if f["severity"] == "error")
            for b in final_bundles
        ),
        "totalFinalGateWarnings": sum(
            sum(1 for f in b["finalGateFindings"] if f["severity"] == "warning")
            for b in final_bundles
        ),
        "pass1CostUsd": round(p1_cost, 6),
        "pass2CostUsd": round(p2_cost, 6),
        "adjudicatorCostUsd": round(adj_cost, 6),
        "totalCostUsd": round(tot_cost, 6),
        "costPerDocUsd": round(tot_cost / max(1, len(final_bundles)), 6),
        "projectedValExt90CostUsd": round((tot_cost / max(1, len(final_bundles))) * 90.0, 2),
        "goldJsonlSha256": hashlib.sha256(gold_jsonl.read_bytes()).hexdigest(),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return final_bundles
