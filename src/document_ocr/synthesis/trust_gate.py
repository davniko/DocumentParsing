"""Automated high-confidence trust gate & R34 parity projection for synthetic B/Ls.

Separates deterministic fail-closed rejections (`severity="reject"`) from soft quality
heuristics (`severity="quarantine"`) so clean synthetic renders pass straight to
`AUTO_TRUST`, while only the ~2-5% flagged edge cases route to `QUARANTINE_REVIEW`.

Also provides unified deterministic R33/R34 parity projection (`Pass A1` declared totals,
`Pass A2` 12-field verbatim printed surface casing, `Pass A3` literal port verification,
and R34 canonicalization) so fresh `paddle_campaign` renders match `synthetic-train.jsonl`
bit-for-bit before entering `HybridTemplatePool` or GRPO difficulty screening.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from document_ocr.labeling_agents.date_grounding import date_fidelity_findings
from document_ocr.labeling_agents.direct_grounding import order_consignment_candidates
from document_ocr.labeling_agents.source_casing import (
    PrintedCaseIndex,
    case_key,
    recover_case,
)
from document_ocr.synthesis.direct_layout.zone_mix import has_ungrounded_target_countries
from document_ocr.synthesis.generators import validate_container_number

TrustSeverity = Literal["reject", "quarantine"]
TrustStatus = Literal["AUTO_TRUST", "QUARANTINE_REVIEW", "REJECT"]


@dataclass(frozen=True, slots=True)
class TrustFlag:
    """One structured audit finding with explicit disposition severity."""

    severity: TrustSeverity
    code: str
    detail: str


@dataclass(frozen=True, slots=True)
class TrustVerdict:
    """Fail-closed disposition for a wording proposal or rendered donor record."""

    status: TrustStatus
    flags: tuple[TrustFlag, ...]

    @property
    def reject_flags(self) -> tuple[TrustFlag, ...]:
        return tuple(f for f in self.flags if f.severity == "reject")

    @property
    def quarantine_flags(self) -> tuple[TrustFlag, ...]:
        return tuple(f for f in self.flags if f.severity == "quarantine")


def verdict_from_flags(flags: Sequence[TrustFlag]) -> TrustVerdict:
    """Compute fail-closed `TrustVerdict` from structured flags."""
    tup = tuple(flags)
    if any(f.severity == "reject" for f in tup):
        return TrustVerdict(status="REJECT", flags=tup)
    if tup:
        return TrustVerdict(status="QUARANTINE_REVIEW", flags=tup)
    return TrustVerdict(status="AUTO_TRUST", flags=())


# ---------------------------------------------------------------------------
# 1. Wording Proposal Trust Gate (pre-render, catches ~85%+ of r32 rejections)
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_BAD_EMAIL_TLD_RE = re.compile(r"\.sae$", re.I)
_GLUED_LEGAL_RE = re.compile(r"[A-Za-z]{4,}PVT\.?LTD\b|[A-Za-z]{4,}CO\.?LTD\b", re.I)
_SAE_SUFFIX_RE = re.compile(r"\bS\.A\.E\.?(?:\b|$)", re.I)
_DOUBLE_PUNCT_RE = re.compile(r",,|\.\.(?!\.)|;;")
_DUMMY_ZIP_RE = re.compile(r"\b0000+\b")
_REPEAT_WORD_RE = re.compile(r"\b([A-Za-z]{3,})\s+\1\b|\bTRADE\s+TRADING\b", re.I)
_MIXED_LANG_STREET_RE = re.compile(
    r"\b(?:AVENIDA|CALLE|RUE|STRASSE|STRAAT|KADE|HAVENKADE|ULICA|VIA|QUAI)\b.*\bSTREET\b",
    re.I,
)
_SIG_TRAIL_CC_RE = re.compile(r"\s+[a-z]{2}\.?$")
_CAMEL_IN_STREET_RE = re.compile(r"\b[A-Z][a-z]+[A-Z][a-z]+\b")
_UNICODE_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_ALLOWED_MIXED_TOKENS: frozenset[str] = frozenset(
    {"GmbH", "Ltd", "Pvt", "Sdn", "Bhd", "PhD", "McDonald", "DeLa"}
)


def _is_midword_case_glitch(token: str) -> bool:
    """Detect LLM casing glitches such as `PRistaniška`, `ATSIMONDrano`, `STOREGade`."""
    if len(token) < 5 or token in _ALLOWED_MIXED_TOKENS:
        return False
    # Leading >=2 uppercase letters immediately followed by >=3 lowercase letters (Unicode-safe)
    prefix_upper = 0
    for ch in token:
        if ch.isupper():
            prefix_upper += 1
        else:
            break
    if prefix_upper >= 2:
        rest = token[prefix_upper:]
        if len(rest) >= 3 and rest.islower():
            return True
    return False


def audit_wording_proposal(
    values: Mapping[str, Any],
    *,
    context: Mapping[str, Any] | None = None,
    target_vessel: str | None = None,
) -> TrustVerdict:
    """Validate additional native wording proposals before rendering.

    Hard-rejects invalid emails, glued legal suffixes, foreign Egypt `S.A.E.` leaks,
    and target vessel contradictions; quarantines mid-word casing glitches, punctuation
    defects, dummy postal codes, repeated words, mixed-language streets, and stub signatures.
    """
    flags: list[TrustFlag] = []
    dest_cc = ""
    orig_cc = ""
    if context is not None:
        dest_cc = str((context.get("destination") or {}).get("country_code") or "").upper()
        orig_cc = str((context.get("origin") or {}).get("country_code") or "").upper()
        if not target_vessel:
            target_vessel = str(((context.get("transport") or {}).get("vesselName")) or "")
    vessel_norm = (target_vessel or "").strip().upper()

    for key, raw_val in values.items():
        if not isinstance(raw_val, str):
            flags.append(
                TrustFlag("reject", "non_string_value", f"{key}: {type(raw_val).__name__}")
            )
            continue
        k_low = key.lower()
        if raw_val != raw_val.strip():
            flags.append(TrustFlag("quarantine", "leading_or_trailing_ws", f"{key}={raw_val!r}"))
        val = raw_val.strip()
        if not val:
            flags.append(TrustFlag("reject", "empty_value", key))
            continue

        # 1. Strict RFC-style email validation
        if "email" in k_low or "mail" in k_low:
            if not _EMAIL_RE.fullmatch(val) or _BAD_EMAIL_TLD_RE.search(val):
                flags.append(TrustFlag("reject", "invalid_email", f"{key}={val!r}"))
            continue

        # 2. Target vessel contradiction check
        if k_low == "vessel" and vessel_norm and val.upper() != vessel_norm:
            flags.append(
                TrustFlag("reject", "vessel_mismatch", f"{key}={val!r} != {vessel_norm!r}")
            )

        # 3. Glued legal suffix & foreign S.A.E. template leakage
        if _GLUED_LEGAL_RE.search(val):
            flags.append(TrustFlag("reject", "glued_legal_suffix", f"{key}={val!r}"))
        if _SAE_SUFFIX_RE.search(val) and dest_cc and dest_cc != "EG" and orig_cc != "EG":
            flags.append(TrustFlag("reject", "egypt_sae_foreign_country", f"{key}: dest={dest_cc}"))

        # 4. Signature sanity checks (allow uppercase/dotted initials like `J.K.`, reject `rn`/`mr`)
        if "signature" in k_low or "signer" in k_low or "signatory" in k_low:
            if len(val) < 4 and val.islower():
                flags.append(TrustFlag("quarantine", "lowercase_stub_signature", f"{key}={val!r}"))
            if _SIG_TRAIL_CC_RE.search(val):
                flags.append(TrustFlag("quarantine", "signature_trailing_cc", f"{key}={val!r}"))

        # 5. Mid-word casing glitch & camelCase street typo
        for tok in _UNICODE_WORD_RE.findall(val):
            if _is_midword_case_glitch(tok):
                flags.append(TrustFlag("quarantine", "midword_case_glitch", f"{key}={tok!r}"))
                break
            if (
                ("address" in k_low or "street" in k_low)
                and _CAMEL_IN_STREET_RE.fullmatch(tok)
                and not tok.startswith(("Mc", "Mac", "De", "La", "Le", "St", "Van"))
            ):
                flags.append(TrustFlag("quarantine", "camel_street_glitch", f"{key}={tok!r}"))
                break

        # 6. Punctuation, dummy zero ZIP, repeated words, mixed-language street
        if _DOUBLE_PUNCT_RE.search(val):
            flags.append(TrustFlag("quarantine", "double_punct", f"{key}={val!r}"))
        if _DUMMY_ZIP_RE.search(val):
            flags.append(TrustFlag("quarantine", "dummy_zero_zip", f"{key}={val!r}"))
        if _REPEAT_WORD_RE.search(val):
            flags.append(TrustFlag("quarantine", "repeated_word", f"{key}={val!r}"))
        if ("address" in k_low or "street" in k_low) and _MIXED_LANG_STREET_RE.search(val):
            flags.append(TrustFlag("quarantine", "mixed_lang_street", f"{key}={val!r}"))

    return verdict_from_flags(flags)


def build_wording_repair_feedback(verdict: TrustVerdict) -> str:
    """Format actionable repair instructions for 1 bounded LLM wording retry."""
    lines = ["Fix the following defects in your previous wording proposal:"]
    for flag in verdict.flags:
        lines.append(f"- [{flag.code}] {flag.detail}")
    lines.append(
        "Use valid standard email addresses (no spaces, real domain TLD), proper spacing in "
        "company suffixes (never MARITIMEPVT.LTD), country-appropriate legal suffixes (never "
        "Egyptian S.A.E. for non-Egypt companies), consistent casing without mid-word typos, "
        "and natural punctuation without double commas or repeated words."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Target Label-Truth & Structural Trust Gate (post-render)
# ---------------------------------------------------------------------------

_GENERIC_DRUM_CONFLICT_RE = re.compile(
    r"\b(?:STEEL|IRON|METAL|PLASTIC|HDPE|FIBRE|FIBER|WOODEN|ALUMIN(?:IUM|UM))\s+DRUMS?\b",
    re.I,
)
_GENERIC_BOX_CONFLICT_RE = re.compile(r"\b(?:WOODEN|TIMBER)\s+CRATES?\b|\bCRATES?\b", re.I)
_GENERIC_PKG_SPECIFIC_RE = re.compile(
    r"\b(?:STEEL\s+DRUMS?|PLASTIC\s+DRUMS?|INTERMEDIATE\s+BULK\s+CONTAINERS?|JUMBO\s+BAGS?|FIBC)\b",
    re.I,
)
_UNIT_MASS_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:KG|KGS|LB|LBS)\.?\s*(?:"
    r"(?:NET|GROSS)?\s*(?:EACH|PER\s+(?:BAG|DRUM|CARTON|BOX|UNIT|PC|PCS|PALLET|PKG|PACKAGE)|"
    r"/\s*(?:BAG|DRUM|CARTON|BOX|UNIT|PC|PCS))"
    r"|(?:(?:STEEL|PLASTIC|WOODEN|PAPER|WOVEN|JUMBO|FIBRE|FIBER|HDPE)\s+)?"
    r"(?:BAGS?|DRUMS?|CARTONS?|BOXES?|PAILS?|SACKS?)"
    r")\b",
    re.I,
)
_PORT_SUFFIX_RE = re.compile(r"\bPORT\b", re.I)
_ICD_PREFIX_RE = re.compile(r"\bICD\b", re.I)
_PORT_NON_SUFFIX_FOLLOW_RE = (
    r"(?:OF|AGENT|GATE|DEPOT|AUTHORITY|TERMINAL|OFFICE|CODE|CHARGES|LIMITS|DUES)"
)
_DA_BOX_CAPTION_RE = re.compile(
    r"^(?:\d+[.)\s]*)?(?:"
    r"(?:DESTINATION|DELIVERY|DISCHARGE|RELEASE)\s+AGENT(?:\s+DETAILS)?|"
    r"AGENT\s+(?:TO\s+CONTACT\s+)?AT\s+(?:DESTINATION|DISCHARGE|P\.?O\.?D\.?)|"
    r"FOR\s+DELIVERY(?:\s+OF\s+GOODS)?\s+PLEASE\s+APPLY(?:\s+TO)?|"
    r"APPLY\s+FOR\s+DELIVERY(?:\s+OF\s+GOODS)?(?:\s+TO)?|"
    r"PLEASE\s+APPLY\s+FOR\s+DELIVERY(?:\s+TO)?|"
    r"DELIVERY\s+INSTRUCTIONS\s*/\s*AGENT|"
    r"FELDELIVEYPLEASEARRLYSERVICES"
    r")\s*[:.]?\s*$",
    re.I,
)
_DA_EMPTY_BOX_NEXT_RE = re.compile(
    r"^(?:PRE-?CARRIAGE|PLACE\s+OF|OCEAN\s+VESSEL|PORT\s+OF|SHIPPED|CHARTER|"
    r"MODE/MEANS|MODES\s+MEANS|ROUTE/|THE\s+PARTICULARS|QUANTITY|IN\s+WITNESS|"
    r"POINT\s+AND\s+COUNTRY|FINAL\s+DESTINATION|FREIGHT|TERMS|PAGE\b|LOADING\s+PIER|"
    r"NOTIFY|CONSIGNEE|SHIPPER|BILL\s+OF\s+LADING|B/L|VESSEL|VOY|HBOL|\(OF\s+WHICH|"
    r"NO\.|NUMBER\s+OF|TRANSH?IPMENT\s+PORT|ALSO\s+NOTIFY|TYPE\s+OF\s+MOVEMENT|"
    r"CARRIER\s+NOT\s+RESPONSIBLE|ORIGINAL\b|OTHERWISE\s+STATED|VOID\.|DULY\s+ENDORSED|"
    r"FOR\s+CARRIAGE|LLOYDS/IMO|PORTTOPORT|RECEIVED\s+BY\s+THE\s+CARRIER|"
    r"DATE\s+OF\s+ISSUE|SIGNED\s+FOR|AS\s+AGENT\s+FOR\s+THE\s+CARRIER)\b",
    re.I,
)
_DA_PARTY_SIGNAL_RE = re.compile(
    r"\b(?:TEL|FAX|PHONE|EMAIL|MAIL|ATTN|STREET|STR\.?|ROAD|RD\.?|AVE(?:NUE)?|BLVD|"
    r"BUILDING|BLDG|FLOOR|TOWER|SUITE|OFFICE|BOX|LTD|LIMITED|LLC|L\.L\.C|INC|CORP|"
    r"GMBH|S\.A\.|S\.A\.R\.L|SARL|B\.V\.|N\.V\.|PTE|SDN|BHD|CO\.|SHIPPING|LOGISTICS|"
    r"MARITIME|FREIGHT|AGENTS?|AGENCY|TRADING|SERVICES|LINES|COMMERCIAL\s+REGISTER)\b|@",
    re.I,
)
_ROUTE_LOCATION_ROLES: tuple[str, ...] = (
    "placeOfReceipt",
    "portOfLoading",
    "transshipmentPort",
    "portOfDischarge",
    "placeOfDelivery",
    "finalDestination",
)
_OCR_CHECK_DIGIT_CONFUSABLES: dict[str, str] = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}
_OCR_CONTAINER_CANDIDATE_RE = re.compile(
    r"(?<![A-Z0-9])([A-Z]{3}[UJZ])[\s\-]?(\d{6})[\s\-]?([A-Z])(?![A-Z0-9])"
)
_CONTAINER_EQUIP_TAG_RE = re.compile(
    r"(?:/\s*(?:HC|HQ|GP|DC|DV|RF|RH|OT|FR|STD)?\s*(?:20|40|45)"
    r"|/\s*(?:20|40|45)\s*(?:HC|HQ|GP|DC|DV|RF|RH|OT|FR)"
    r"|(?:20|40|45)\s*['\"\u2032]?\s*(?:HC|HQ|GP|DC|DV|RF|RH|OT|FR|FT)\b)",
    re.I,
)


def _check_ocr_corrupted_unlabeled_containers(
    target: Mapping[str, Any],
    raw_text: str,
) -> list[TrustFlag]:
    """Detect OCR check-digit-corrupted ISO-6346 container IDs dropped from GT labels.

    Catches cases like `STVU 738291B/HC40` (`B->8`, valid ISO-6346) or `JMTU936128S/HC40`
    (`S->5` paired with explicit `/HC40` equipment tag) where a labeler silently dropped the
    container from `containerInformation`. Verified at 0 false positives across 19,760 clean docs.
    """
    containers = target.get("containerInformation") or []
    gt_ids = {
        _norm_alnum(str(ctr.get("equipmentIdentifier") or ""))
        for ctr in containers
        if isinstance(ctr, Mapping) and ctr.get("equipmentIdentifier")
    }
    known_other: set[str] = set()
    for key in ("billOfLadingNumber", "bookingNumber", "masterBillOfLadingNumber"):
        val = target.get(key)
        if isinstance(val, str) and val.strip():
            known_other.add(_norm_alnum(val))
    for ctr in containers:
        if not isinstance(ctr, Mapping):
            continue
        for seal in ctr.get("sealNumbers") or []:
            if isinstance(seal, str) and seal.strip():
                known_other.add(_norm_alnum(seal))

    flags: list[TrustFlag] = []
    seen_tokens: set[str] = set()
    for raw_line in raw_text.splitlines():
        upper_line = raw_line.upper()
        has_equip_tag = bool(_CONTAINER_EQUIP_TAG_RE.search(upper_line))
        for match in _OCR_CONTAINER_CANDIDATE_RE.finditer(upper_line):
            owner, serial, chk_char = match.group(1), match.group(2), match.group(3)
            repaired_digit = _OCR_CHECK_DIGIT_CONFUSABLES.get(chk_char)
            if repaired_digit is None:
                continue
            token = f"{owner}{serial}{chk_char}"
            if token in seen_tokens or token in gt_ids:
                continue
            if any(token in other or other in token for other in known_other if len(other) >= 8):
                continue
            repaired = f"{owner}{serial}{repaired_digit}"
            if repaired in gt_ids:
                continue
            if validate_container_number(repaired) or has_equip_tag:
                seen_tokens.add(token)
                reason = "iso6346_repair" if validate_container_number(repaired) else "equip_tag"
                flags.append(
                    TrustFlag(
                        "reject",
                        "unlabeled_ocr_corrupted_container",
                        f"ocr={token!r} repaired={repaired!r} ({reason}) missing from GT",
                    )
                )
    return flags


def _norm_alnum(text: str) -> str:
    return "".join(ch for ch in text.upper() if ch.isalnum())


def _check_no_empty_or_nan(obj: Any, path: str = "") -> list[TrustFlag]:
    flags: list[TrustFlag] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            flags.extend(_check_no_empty_or_nan(value, f"{path}/{key}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            flags.extend(_check_no_empty_or_nan(item, f"{path}/{idx}"))
    elif isinstance(obj, str):
        if not obj.strip():
            flags.append(TrustFlag("reject", "empty_string", path))
    elif isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        flags.append(TrustFlag("reject", "non_finite_float", path))
    return flags


def _has_duplicated_address_clause(text: str) -> bool:
    """Detect accidentally duplicated 3+ word street/premise phrases (low FP rate)."""
    # Check adjacent or near-adjacent repetition of 3+ non-trivial tokens
    toks = re.findall(r"[A-Za-z0-9]+", text.lower())
    if len(toks) < 6:
        return False
    for n_gram in (4, 3):
        seen_pos: dict[tuple[str, ...], int] = {}
        for i in range(len(toks) - n_gram + 1):
            gram = tuple(toks[i : i + n_gram])
            # Ignore boilerplate/numeric-only tokens or short connector words
            if sum(len(w) >= 4 and w.isalpha() for w in gram) < 2:
                continue
            prev = seen_pos.get(gram)
            if prev is not None and i - prev >= n_gram and i - prev <= n_gram + 4:
                return True
            seen_pos[gram] = i
    return False


def check_pass_a3_literal_ports(
    target: Mapping[str, Any],
    raw_text: str,
    *,
    pages: Sequence[Mapping[str, Any]] | None = None,
    physical_blocks: Sequence[str] | None = None,
) -> list[TrustFlag]:
    """Pass A3 check: verify route/place names appear in OCR and did not strip a `PORT` suffix."""
    flags: list[TrustFlag] = []
    norm_upper = re.sub(r"\s+", " ", raw_text.upper())
    col_upper: str | None = None
    block_uppers = (
        tuple(re.sub(r"\s+", " ", b.upper()) for b in physical_blocks) if physical_blocks else ()
    )
    # Preserve line boundaries for `<NAME> PORT` suffix checks so a port name at the end of line N
    # never fuses with `PORT OF DISCHARGE` on line N+1.
    lines_upper = [re.sub(r"[ \t]+", " ", ln.strip().upper()) for ln in raw_text.splitlines()]
    locations: list[tuple[str, str]] = []
    route = target.get("route") or {}
    for role in _ROUTE_LOCATION_ROLES:
        loc = route.get(role)
        if isinstance(loc, Mapping) and loc.get("name"):
            locations.append((f"/route/{role}/name", str(loc["name"])))
    poi = target.get("placeOfIssue")
    if isinstance(poi, Mapping) and poi.get("name"):
        locations.append(("/placeOfIssue/name", str(poi["name"])))
    pay = (target.get("freight") or {}).get("paymentPlace")
    if isinstance(pay, Mapping) and pay.get("name"):
        locations.append(("/freight/paymentPlace/name", str(pay["name"])))

    for ptr, name in locations:
        name_norm = re.sub(r"\s+", " ", name.strip().upper())
        found_exact = name_norm in norm_upper or any(name_norm in blk for blk in block_uppers)
        if not found_exact and pages is not None:
            if col_upper is None:
                col_upper = re.sub(r"\s+", " ", _column_grouped_text(pages).upper())
            found_exact = name_norm in col_upper
        if not found_exact:
            flags.append(TrustFlag("reject", "place_not_in_ocr", f"{ptr}={name!r}"))
            continue
        if re.search(r"\bPORT\s+PORT\b|\bICD\s+ICD\b", name_norm) or any(
            re.search(rf"(?<![A-Z0-9]){re.escape(name_norm)}\s+PORT\b", ln)
            for ln in lines_upper
            if name_norm.endswith(" PORT")
        ):
            flags.append(TrustFlag("reject", "doubled_port_or_icd_affix", f"{ptr}={name!r}"))
        if not _PORT_SUFFIX_RE.search(name_norm) and ptr.startswith("/route/"):
            # Match `<NAME> PORT` or glued `<NAME>PORT` on the same line, excluding captions and
            # non-port-name phrases like `PORT OF DISCHARGE`, `PORT AGENT`, or `PORT GATE`.
            # Do NOT waive when `<NAME>` also appears bare in an address or placeOfIssue: if a
            # route box prints `KUWAIT PORT` or `HAMBANTOTA PORT`, stripping `PORT` teaches RLVR
            # to strip literal port suffixes on real documents.
            port_pat = re.compile(
                rf"(?<![A-Z0-9]){re.escape(name_norm)} ?PORT(?! {_PORT_NON_SUFFIX_FOLLOW_RE}\b)\b"
            )
            if any(port_pat.search(ln) for ln in lines_upper):
                flags.append(TrustFlag("reject", "stripped_port_suffix", f"{ptr}={name!r}"))
        if not _ICD_PREFIX_RE.search(name_norm) and ptr.startswith("/route/"):
            # Match `ICD <NAME>` on the same line (e.g. `ICD WONSAN`, `ICD HYDERABAD`) when a
            # route target stripped the literal `ICD` inland-depot prefix (placeOfIssue stays bare).
            icd_pat = re.compile(rf"\bICD {re.escape(name_norm)}(?![A-Z0-9])")
            if any(icd_pat.search(ln) for ln in lines_upper):
                flags.append(TrustFlag("reject", "stripped_icd_prefix", f"{ptr}={name!r}"))

    # Verify goods origin name/identifier and party contact emails appear in realized OCR.
    # Zone-mixed Flow/Inpaint layouts can drop an upper `Point and Country of Origin` box
    # while keeping `goodsItemDetails[*].origin` in the target; reject fail-closed so RLVR
    # never trains on invisible ground-truth values.
    raw_alnum: str | None = None
    col_alnum: str | None = None
    block_alnums: tuple[str, ...] | None = None

    def _witness_in_ocr(val: str) -> bool:
        nonlocal col_upper, raw_alnum, col_alnum, block_alnums
        val_norm = re.sub(r"\s+", " ", val.strip().upper())
        if not val_norm:
            return True
        if val_norm in norm_upper or any(val_norm in blk for blk in block_uppers):
            return True
        if pages is not None:
            if col_upper is None:
                col_upper = re.sub(r"\s+", " ", _column_grouped_text(pages).upper())
            if val_norm in col_upper:
                return True
        val_alnum = _norm_alnum(val_norm)
        if len(val_alnum) < 2:
            return True
        if raw_alnum is None:
            raw_alnum = _norm_alnum(norm_upper)
        if val_alnum in raw_alnum:
            return True
        if pages is not None and col_upper is not None:
            if col_alnum is None:
                col_alnum = _norm_alnum(col_upper)
            if val_alnum in col_alnum:
                return True
        if block_uppers:
            if block_alnums is None:
                block_alnums = tuple(_norm_alnum(b) for b in block_uppers)
            if any(val_alnum in b for b in block_alnums):
                return True
        return False

    for gi, goods in enumerate(target.get("goodsItemDetails") or []):
        if not isinstance(goods, Mapping):
            continue
        origin = goods.get("origin")
        if not isinstance(origin, Mapping):
            continue
        if origin.get("name") and not _witness_in_ocr(str(origin["name"])):
            flags.append(
                TrustFlag(
                    "reject",
                    "goods_origin_not_in_ocr",
                    f"/goodsItemDetails/{gi}/origin/name={origin['name']!r}",
                )
            )
        if origin.get("identifier") and not _witness_in_ocr(str(origin["identifier"])):
            flags.append(
                TrustFlag(
                    "reject",
                    "goods_origin_not_in_ocr",
                    f"/goodsItemDetails/{gi}/origin/identifier={origin['identifier']!r}",
                )
            )

    parties = target.get("parties") or {}
    if isinstance(parties, Mapping):
        party_entries: list[tuple[str, Any]] = [
            (f"/parties/{role}", parties.get(role))
            for role in ("shipper", "consignee", "deliveryAgent", "forwardingAgent")
        ]
        for ni, np_obj in enumerate(parties.get("notifyParties") or []):
            party_entries.append((f"/parties/notifyParties/{ni}", np_obj))
        for p_ptr, p_obj in party_entries:
            if not isinstance(p_obj, Mapping):
                continue
            cd = p_obj.get("contactDetails")
            if not isinstance(cd, Mapping):
                continue
            for ei, email in enumerate(cd.get("emailAddresses") or []):
                if email and not _witness_in_ocr(str(email)):
                    flags.append(
                        TrustFlag(
                            "reject",
                            "contact_email_not_in_ocr",
                            f"{p_ptr}/contactDetails/emailAddresses/{ei}={email!r}",
                        )
                    )
    return flags


def _check_unlabeled_delivery_agent_box(
    target: Mapping[str, Any],
    *,
    pages: Sequence[Mapping[str, Any]],
) -> list[TrustFlag]:
    """Reject docs where GT lacks `parties.deliveryAgent` yet a spatial DA box prints a party."""

    parties = target.get("parties") or {}
    if not isinstance(parties, Mapping) or parties.get("deliveryAgent"):
        return []

    known_party_tokens: set[str] = set()
    for val in parties.values():
        items = val if isinstance(val, list) else [val]
        for party in items:
            if not isinstance(party, Mapping):
                continue
            for fld in ("name", "addressLine"):
                for word in re.findall(r"[A-Za-z]{4,}", str(party.get(fld) or "").upper()):
                    known_party_tokens.add(word)

    for pg in pages:
        width = max(float(pg.get("width") or 1000.0), 1.0)
        height = max(float(pg.get("height") or 1000.0), 1.0)
        regs = pg.get("regions") or []
        for idx, reg in enumerate(regs):
            txt = str(reg.get("text") or "").strip()
            if not _DA_BOX_CAPTION_RE.match(txt):
                continue
            bx = reg.get("box")
            if not bx or len(bx) < 4:
                continue
            hx1, _hy1, hx2, hy2 = (
                float(bx[0]) / width,
                float(bx[1]) / height,
                float(bx[2]) / width,
                float(bx[3]) / height,
            )
            below: list[tuple[float, str]] = []
            for j, r2 in enumerate(regs):
                if j == idx:
                    continue
                b2 = r2.get("box")
                if not b2 or len(b2) < 4:
                    continue
                x1, y1 = float(b2[0]) / width, float(b2[1]) / height
                if hy2 - 0.002 <= y1 <= hy2 + 0.11 and hx1 - 0.03 <= x1 <= max(
                    hx2 + 0.06, hx1 + 0.22
                ):
                    t2 = str(r2.get("text") or "").strip()
                    if not t2 or _DA_EMPTY_BOX_NEXT_RE.match(t2):
                        continue
                    below.append((y1, t2))
            below.sort()
            unlabeled: list[str] = []
            for _, t2 in below[:6]:
                words = set(re.findall(r"[A-Za-z]{4,}", t2.upper()))
                if words and len(words & known_party_tokens) / len(words) >= 0.5:
                    continue
                unlabeled.append(t2)
            if unlabeled and any(_DA_PARTY_SIGNAL_RE.search(line) for line in unlabeled):
                preview = " | ".join(unlabeled[:3])
                return [
                    TrustFlag(
                        "reject",
                        "unlabeled_delivery_agent_box",
                        f"hdr={txt!r} -> {preview!r}",
                    )
                ]
    return []


_MONTH_ABBRS: tuple[tuple[str, ...], ...] = (
    ("JAN", "ENERO", "JANV", "JANUAR"),
    ("FEB", "FEV", "FEBR"),
    ("MAR", "MAERZ", "MARZ", "MARS"),
    ("APR", "ABR", "AVR"),
    ("MAY", "MAI", "MAG"),
    ("JUN", "JUIN", "GIU"),
    ("JUL", "JUIL", "LUG"),
    ("AUG", "AGO", "AOUT"),
    ("SEP", "SEPT", "SET"),
    ("OCT", "OKT", "OTT"),
    ("NOV",),
    ("DEC", "DEZ", "DIC"),
)


def _iso_date_witness_in_ocr(iso_date: str, ocr_upper: str) -> bool:
    """Verify an ISO `YYYY-MM-DD` date's year, month (numeric or name), and day occur in OCR."""
    match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", iso_date.strip())
    if match is None:
        return False
    year_4, month_2, day_2 = match.group(1), match.group(2), match.group(3)
    month_int = int(month_2)
    day_int = int(day_2)
    if not (1 <= month_int <= 12 and 1 <= day_int <= 31):
        return False
    year_ok = bool(re.search(rf"(?<!\d)(?:{year_4}|{year_4[2:]})(?!\d)", ocr_upper))
    day_ok = bool(re.search(rf"(?<!\d)0?{day_int}(?!\d)", ocr_upper))
    month_names = "|".join(_MONTH_ABBRS[month_int - 1])
    month_ok = bool(
        re.search(rf"(?<!\d)0?{month_int}(?!\d)|(?<![A-Z])(?:{month_names})", ocr_upper)
    )
    return year_ok and day_ok and month_ok


def _check_source_fidelity_witnesses(
    target: Mapping[str, Any],
    raw_text: str,
    *,
    pages: Sequence[Mapping[str, Any]] | None = None,
    physical_blocks: Sequence[str] | None = None,
) -> list[TrustFlag]:
    """Fail-closed OCR witness checks for HS codes, transport IDs, dates, and negotiability.

    Complements Pass A3 (`route`, `placeOfIssue`, `origin`, `email`) and container/seal checks
    by ensuring HS codes, `vesselName`, `voyageNumber`, `vesselImoNumber`, and dates appear
    cleanly in OCR (including column-grouped reading order for multi-line wrapped boxes) without
    box-overlap collisions (e.g. `1008211607Hehalf` or `APL BOSTON395AL 'AQABAH`).
    """
    flags: list[TrustFlag] = []
    haystacks: list[str] = [raw_text]
    if pages is not None:
        col_text = _column_grouped_text(pages)
        if col_text:
            haystacks.append(col_text)
    if physical_blocks:
        haystacks.extend(b for b in physical_blocks if b)

    # 1. HS codes: permit presentation separators (.,:- and spaces) and adjacent comma/prefix
    #    lists (`HS CODE:7506.10-1089,8708.22-6210`, `HSCODE9111209220`), while rejecting absent
    #    codes and trailing alphanumeric collisions (`1008211607Hehalf`).
    for gi, goods in enumerate(target.get("goodsItemDetails") or []):
        if not isinstance(goods, Mapping):
            continue
        for hi, code in enumerate(goods.get("hsCodes") or []):
            if not isinstance(code, str) or not code.isascii():
                continue
            digits = re.sub(r"[ .,:\-]", "", code)
            if not re.fullmatch(r"[0-9]{6,20}", digits):
                continue
            hs_pat = re.compile(
                r"(?<![0-9])" + r"[.,:\s-]*".join(digits) + r"(?![A-Za-z0-9]|[.:-]\d)",
                re.IGNORECASE,
            )
            if not any(hs_pat.search(h) is not None for h in haystacks):
                flags.append(
                    TrustFlag(
                        "reject",
                        "hs_code_missing_or_collided_in_ocr",
                        f"/goodsItemDetails/{gi}/hsCodes/{hi}={code!r}",
                    )
                )

    # 2. Transport identifiers: word-boundary match in raw OCR, column-grouped OCR, or physical
    #    blocks so wrapped boxes pass while absent/fused values (`APL BOSTON395AL`) fail closed.
    transport = target.get("transport")
    if isinstance(transport, Mapping):
        for field in ("vesselName", "vesselImoNumber", "voyageNumber"):
            val = transport.get(field)
            if not isinstance(val, str):
                continue
            chars = [c for c in val if c.isalnum()]
            if not chars:
                continue
            tr_pat = re.compile(
                r"(?<!\w)" + r"[\W_]*".join(map(re.escape, chars)) + r"(?!\w)",
                re.IGNORECASE,
            )
            if not any(tr_pat.search(h) is not None for h in haystacks):
                flags.append(
                    TrustFlag(
                        "reject",
                        "transport_missing_or_collided_in_ocr",
                        f"/transport/{field}={val!r}",
                    )
                )

    # 3. Issue & shipped-on-board dates must be grounded in raw or column-grouped OCR.
    combined_text = "\n".join(haystacks)
    combined_upper = combined_text.upper()
    for date_field in ("issueDate", "shippedOnBoardDate"):
        date_val = target.get(date_field)
        if (
            isinstance(date_val, str)
            and date_val.strip()
            and not _iso_date_witness_in_ocr(date_val, combined_upper)
        ):
                flags.append(
                    TrustFlag(
                        "reject",
                        "date_missing_ocr_witness",
                        f"/{date_field}={date_val!r}",
                    )
                )
    date_findings = date_fidelity_findings(dict(target), raw_text)
    if date_findings and len(haystacks) > 1:
        date_findings = date_fidelity_findings(dict(target), combined_text)
    for finding in date_findings:
        flags.append(
            TrustFlag(
                "reject",
                "date_missing_ocr_witness",
                f"{finding.field}: {finding.explanation}",
            )
        )

    # 4. Affirmative order-consignment wording with non-negotiable label routes to quarantine.
    if target.get("negotiability") != "negotiable":
        order_hits = order_consignment_candidates(raw_text)
        if order_hits:
            flags.append(
                TrustFlag(
                    "quarantine",
                    "order_consignment_non_negotiable",
                    f"negotiability={target.get('negotiability')!r} vs {order_hits[:2]!r}",
                )
            )

    return flags


def audit_target_label_truth(
    target: Mapping[str, Any],
    *,
    raw_text: str | None = None,
    pages: Sequence[Mapping[str, Any]] | None = None,
    physical_blocks: Sequence[str] | None = None,
    require_grounded_countries: bool = False,
) -> TrustVerdict:
    """Run deterministic structural + label-truth checks on a canonicalized B/L target."""
    flags: list[TrustFlag] = []
    flags.extend(_check_no_empty_or_nan(target))

    raw_alnum = _norm_alnum(raw_text) if raw_text is not None else None
    block_alnums = [_norm_alnum(b) for b in physical_blocks] if physical_blocks else ()

    # 1. Container IDs (ISO-6346 + uniqueness + OCR witness) and seal witnesses
    containers = target.get("containerInformation") or []
    eq_ids: list[str] = []
    for ci, ctr in enumerate(containers):
        cid = str(ctr.get("equipmentIdentifier") or "").strip()
        eq_ids.append(cid)
        if not validate_container_number(cid):
            flags.append(TrustFlag("reject", "invalid_iso6346_container", f"ctr[{ci}]={cid!r}"))
        elif raw_alnum is not None:
            cid_norm = _norm_alnum(cid)
            if cid_norm not in raw_alnum and not any(cid_norm in b for b in block_alnums):
                flags.append(
                    TrustFlag("reject", "container_missing_ocr_witness", f"ctr[{ci}]={cid!r}")
                )
        for seal in ctr.get("sealNumbers") or []:
            if raw_alnum is not None:
                s_norm = _norm_alnum(str(seal))
                if (
                    s_norm
                    and s_norm not in raw_alnum
                    and not any(s_norm in b for b in block_alnums)
                ):
                    flags.append(TrustFlag("reject", "seal_missing_ocr_witness", f"{cid}:{seal!r}"))
    if len(eq_ids) != len(set(eq_ids)):
        flags.append(TrustFlag("reject", "duplicate_container_id", str(eq_ids)))
    eq_set = set(eq_ids)

    # 2. Party duplicated-clause check
    parties = target.get("parties") or {}
    for role in ("shipper", "consignee", "deliveryAgent", "forwardingAgent"):
        p_obj = parties.get(role)
        if isinstance(p_obj, Mapping):
            addr = str(p_obj.get("addressLine") or "")
            if _has_duplicated_address_clause(addr):
                flags.append(
                    TrustFlag(
                        "quarantine", "duplicated_address_clause", f"parties.{role}.addressLine"
                    )
                )
    for idx, np_obj in enumerate(parties.get("notifyParties") or []):
        if isinstance(np_obj, Mapping):
            addr = str(np_obj.get("addressLine") or "")
            if _has_duplicated_address_clause(addr):
                flags.append(
                    TrustFlag(
                        "quarantine",
                        "duplicated_address_clause",
                        f"parties.notifyParties[{idx}].addressLine",
                    )
                )

    # 3. Goods allocation conservation + package specificity + per-unit mass consistency
    for gi, goods in enumerate(target.get("goodsItemDetails") or []):
        pkgs = goods.get("numberAndTypeOfPackages") or []
        allocs = goods.get("splitGoodsPlacement") or []
        alloc_ids = [str(a.get("equipmentIdentifier") or "") for a in allocs]
        if len(alloc_ids) != len(set(alloc_ids)):
            flags.append(TrustFlag("reject", "duplicate_allocation_container", f"goods[{gi}]"))
        if set(alloc_ids) - eq_set:
            flags.append(
                TrustFlag(
                    "reject",
                    "allocation_unknown_container",
                    f"goods[{gi}]: {sorted(set(alloc_ids) - eq_set)}",
                )
            )
        if (
            pkgs
            and allocs
            and set(alloc_ids) == eq_set
            and all(isinstance(a.get("packageQuantity"), int) for a in allocs)
            and all(isinstance(p.get("packageQuantity"), int) for p in pkgs)
        ):
            alloc_sum = sum(int(a["packageQuantity"]) for a in allocs)
            pkg_sum = sum(int(p["packageQuantity"]) for p in pkgs)
            if alloc_sum != pkg_sum:
                flags.append(
                    TrustFlag(
                        "reject",
                        "allocation_quantity_mismatch",
                        f"goods[{gi}]: alloc_sum={alloc_sum} != pkg_sum={pkg_sum}",
                    )
                )

        desc = str(goods.get("description") or "")
        cats = {str(p.get("typeCategory") or "") for p in pkgs}
        if "PACKAGE_DRUM" in cats and _GENERIC_DRUM_CONFLICT_RE.search(desc):
            flags.append(
                TrustFlag(
                    "quarantine",
                    "pkg_specificity_conflict",
                    f"goods[{gi}]: PACKAGE_DRUM vs material drum wording in description",
                )
            )
        if (
            any(
                c
                in ("PACKAGE_BOX", "PACKAGE_BOX_WOODEN", "PACKAGE_BOX_WOODEN_NATURAL_WOOD_ORDINARY")
                for c in cats
            )
            and not any("CRATE" in c for c in cats)
            and _GENERIC_BOX_CONFLICT_RE.search(desc)
        ):
            flags.append(
                TrustFlag(
                    "quarantine",
                    "pkg_specificity_conflict",
                    f"goods[{gi}]: PACKAGE_BOX vs crate wording in description",
                )
            )
        if cats == {"PACKAGE_PACKAGE"} and _GENERIC_PKG_SPECIFIC_RE.search(desc):
            flags.append(
                TrustFlag(
                    "quarantine",
                    "pkg_specificity_conflict",
                    f"goods[{gi}]: generic PACKAGE_PACKAGE vs specific container noun",
                )
            )

        tot_qty = sum(
            int(p["packageQuantity"]) for p in pkgs if isinstance(p.get("packageQuantity"), int)
        )
        nw = (goods.get("netWeight") or {}).get("value")
        gw = (goods.get("grossWeight") or {}).get("value")
        if tot_qty > 0 and (nw is not None or gw is not None):
            refs = [float(x) for x in (nw, gw) if x is not None and float(x) > 0]
            if refs:
                for match in _UNIT_MASS_RE.finditer(desc):
                    unit_val = float(match.group(1))
                    implied = tot_qty * unit_val
                    if all(abs(implied - ref) / ref > 0.05 for ref in refs):
                        flags.append(
                            TrustFlag(
                                "quarantine",
                                "unit_mass_contradiction",
                                f"goods[{gi}]: {tot_qty}x{unit_val} ({implied:.1f}) != {refs}",
                            )
                        )
                        break

    # 4. Pass A3 literal port check + OCR source-fidelity witnesses (when raw_text supplied)
    if raw_text is not None:
        flags.extend(
            check_pass_a3_literal_ports(
                target, raw_text, pages=pages, physical_blocks=physical_blocks
            )
        )
        flags.extend(
            _check_source_fidelity_witnesses(
                target, raw_text, pages=pages, physical_blocks=physical_blocks
            )
        )
        flags.extend(_check_ocr_corrupted_unlabeled_containers(target, raw_text))
        if require_grounded_countries and has_ungrounded_target_countries(
            raw_text, dict(target)
        ):
            flags.append(
                TrustFlag(
                    "reject",
                    "ungrounded_target_country",
                    "target country lacks a grounded OCR name or standard alias witness",
                )
            )

    # 5. Unlabeled spatial delivery-agent box check (when pages supplied)
    if pages is not None:
        flags.extend(_check_unlabeled_delivery_agent_box(target, pages=pages))

    return verdict_from_flags(flags)


# ---------------------------------------------------------------------------
# 3. Unified R33/R34 Parity Projection (Pass A1 Totals + Pass A2 12-Field Casing)
# ---------------------------------------------------------------------------

_ONES: dict[str, int] = {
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
_TENS: dict[str, int] = {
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
    re.I,
)
_WORD_NUM_RUN_RE = re.compile(
    r"\b(?:(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)"
    r"(?:[ \t\-]+(?:and[ \t\-]+)?)*)+\b",
    re.I,
)
# Horizontal space only (` `) — never `\s`, which would fuse adjacent OCR lines across `\n`.
_FLOAT_TOKEN_RE = re.compile(r"(?<!\d)\d+(?:[., ']\d{3})*(?:[.,]\d+)?(?!\d)")


def _extract_word_integers(text: str) -> set[int]:
    """Parse spelled-out English cardinal integers (e.g. 'SIX HUNDRED NINETY FIVE' -> 695)."""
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
            if word in _ONES:
                current += _ONES[word]
            elif word in _TENS:
                current += _TENS[word]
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
    """Parse numeric tokens from OCR for exact & 1-ULP IEEE-754 float artifact matching."""
    values: list[float] = []
    for match in _FLOAT_TOKEN_RE.finditer(text):
        raw = match.group(0).replace(" ", "").replace("'", "")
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


def _num_exact_in_ocr(val: int | float, text: str) -> bool:
    """Match Pass A1 exact digit check (horizontal-space/comma/dot grouping + trailing 0s)."""
    if isinstance(val, int) or (isinstance(val, float) and val.is_integer()):
        iv = round(val)
        s = str(iv)
        if len(s) >= 4:
            parts: list[str] = []
            rem = s
            while len(rem) > 3:
                parts.append(rem[-3:])
                rem = rem[:-3]
            parts.append(rem)
            parts.reverse()
            pat = r"(?<!\d)" + r"[., ']?".join(parts) + r"(?:[.,]0+)?(?!\d)"
        else:
            pat = r"(?<!\d)" + re.escape(s) + r"(?:[.,]0+)?(?!\d)"
        return bool(re.search(pat, text))
    s = f"{val:.6f}".rstrip("0").rstrip(".")
    if "." not in s:
        return _num_exact_in_ocr(int(s), text)
    ip, fp = s.split(".")
    if len(ip) >= 4:
        parts = []
        rem = ip
        while len(rem) > 3:
            parts.append(rem[-3:])
            rem = rem[:-3]
        parts.append(rem)
        parts.reverse()
        ipat = r"[., ']?".join(parts)
    else:
        ipat = re.escape(ip)
    pat = r"(?<!\d)" + ipat + r"[.,]" + re.escape(fp) + r"0*(?!\d)"
    return bool(re.search(pat, text))


def _is_printed_in_ocr(
    val: int | float,
    *,
    raw_text: str,
    word_ints: set[int],
    ocr_floats: list[float],
) -> bool:
    if _num_exact_in_ocr(val, raw_text):
        return True
    if isinstance(val, int) or (isinstance(val, float) and val.is_integer()):
        if round(val) in word_ints:
            return True
    else:
        fval = float(val)
        tol = 1e-5 * max(1.0, abs(fval))
        for candidate in ocr_floats:
            if abs(candidate - fval) <= tol:
                return True
    return False


def apply_pass_a1_declared_totals(
    target: dict[str, Any],
    raw_text: str,
) -> list[dict[str, Any]]:
    """Apply R33 Pass A1 in-place: drop unprinted synthetic sums for qty/weight/volume."""
    edits: list[dict[str, Any]] = []
    word_ints: set[int] | None = None
    ocr_floats: list[float] | None = None

    def ensure_aux() -> tuple[set[int], list[float]]:
        nonlocal word_ints, ocr_floats
        if word_ints is None:
            word_ints = _extract_word_integers(raw_text)
        if ocr_floats is None:
            ocr_floats = _extract_ocr_floats(raw_text)
        return word_ints, ocr_floats

    for gi, goods in enumerate(target.get("goodsItemDetails") or []):
        pkgs = goods.get("numberAndTypeOfPackages")
        if isinstance(pkgs, list):
            new_pkgs: list[dict[str, Any]] = []
            changed = False
            for pi, pkg in enumerate(pkgs):
                qty = pkg.get("packageQuantity")
                if qty is not None and not _num_exact_in_ocr(qty, raw_text):
                    wi, of = ensure_aux()
                    if not _is_printed_in_ocr(qty, raw_text=raw_text, word_ints=wi, ocr_floats=of):
                        pkg = {k: v for k, v in pkg.items() if k != "packageQuantity"}
                        changed = True
                        pkg_path = (
                            f"/goodsItemDetails/{gi}/numberAndTypeOfPackages/{pi}/packageQuantity"
                        )
                        edits.append(
                            {
                                "path": pkg_path,
                                "action": "omit_unprinted_sum",
                                "before": qty,
                            }
                        )
                new_pkgs.append(pkg)
            if changed:
                deduped: list[dict[str, Any]] = []
                seen_type_only: set[tuple[tuple[str, Any], ...]] = set()
                for item in new_pkgs:
                    if "packageQuantity" not in item:
                        sig = tuple(sorted(item.items()))
                        if sig in seen_type_only:
                            continue
                        seen_type_only.add(sig)
                    deduped.append(item)
                goods["numberAndTypeOfPackages"] = deduped

        pls = goods.get("splitGoodsPlacement")
        if isinstance(pls, list):
            for pli, pl in enumerate(pls):
                qty = pl.get("packageQuantity")
                if qty is not None and not _num_exact_in_ocr(qty, raw_text):
                    wi, of = ensure_aux()
                    if not _is_printed_in_ocr(qty, raw_text=raw_text, word_ints=wi, ocr_floats=of):
                        del pl["packageQuantity"]
                        pl_path = (
                            f"/goodsItemDetails/{gi}/splitGoodsPlacement/{pli}/packageQuantity"
                        )
                        edits.append(
                            {
                                "path": pl_path,
                                "action": "omit_unprinted_sum",
                                "before": qty,
                            }
                        )

        for fld in ("grossWeight", "netWeight", "volume"):
            obj = goods.get(fld)
            if isinstance(obj, dict) and obj.get("value") is not None:
                val = obj["value"]
                if not _num_exact_in_ocr(val, raw_text):
                    wi, of = ensure_aux()
                    if not _is_printed_in_ocr(val, raw_text=raw_text, word_ints=wi, ocr_floats=of):
                        del goods[fld]
                        edits.append(
                            {
                                "path": f"/goodsItemDetails/{gi}/{fld}",
                                "action": "omit_unprinted_sum",
                                "before": obj,
                            }
                        )
    return edits


def _iter_12_literal_fields(target: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    poi = target.get("placeOfIssue")
    if isinstance(poi, Mapping) and poi.get("name"):
        yield "/placeOfIssue/name", str(poi["name"])
    freight = target.get("freight") or {}
    pay = freight.get("paymentPlace")
    if isinstance(pay, Mapping) and pay.get("name"):
        yield "/freight/paymentPlace/name", str(pay["name"])
    tr = target.get("transport") or {}
    if tr.get("vesselName"):
        yield "/transport/vesselName", str(tr["vesselName"])
    route = target.get("route") or {}
    for role in _ROUTE_LOCATION_ROLES:
        loc = route.get(role)
        if isinstance(loc, Mapping) and loc.get("name"):
            yield f"/route/{role}/name", str(loc["name"])
    for role, val in (target.get("parties") or {}).items():
        entries = enumerate(val) if isinstance(val, list) else [(None, val)]
        for idx, party in entries:
            if isinstance(party, Mapping):
                contact = (party.get("contactDetails") or {}).get("contactName")
                if contact:
                    prefix = f"/parties/{role}" + (f"/{idx}" if idx is not None else "")
                    yield f"{prefix}/contactDetails/contactName", str(contact)
    for gi, goods in enumerate(target.get("goodsItemDetails") or []):
        origin = goods.get("origin")
        if isinstance(origin, Mapping) and origin.get("name"):
            yield f"/goodsItemDetails/{gi}/origin/name", str(origin["name"])
        for hi, text in enumerate(goods.get("handlingInstructions") or []):
            yield f"/goodsItemDetails/{gi}/handlingInstructions/{hi}", str(text)


def _assign_ptr(target: dict[str, Any], ptr: str, value: str) -> None:
    parts = ptr.strip("/").split("/")
    cur: Any = target
    for part in parts[:-1]:
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    last = parts[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


def _column_grouped_text(pages: Sequence[Mapping[str, Any]]) -> str:
    blocks: list[str] = []
    for pg in pages:
        w = max(float(pg.get("width") or 1000.0), 1.0)
        h = max(float(pg.get("height") or 1000.0), 1.0)
        chains: list[list[Any]] = []
        for reg in pg.get("regions") or []:
            bx = reg["box"]
            x1, y1 = float(bx[0]) / w, float(bx[1]) / h
            best_idx: int | None = None
            best_dist = 1e9
            for idx, ch in enumerate(chains):
                dx = abs(x1 - ch[0])
                dy = y1 - ch[1]
                if dx <= 0.035 and -0.005 <= dy <= 0.035:
                    dist = dx * 2.0 + max(0.0, dy)
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = idx
            if best_idx is not None:
                chains[best_idx][0] = x1
                chains[best_idx][1] = y1
                chains[best_idx][2].append(str(reg["text"]))
            else:
                chains.append([x1, y1, [str(reg["text"])]])
        for _, _, lines in chains:
            blocks.append(" ".join(lines))
    return "\n\n".join(blocks)


def _recover_case_with_semicolon(
    ptr: str,
    value: str,
    full_idx: PrintedCaseIndex,
    owned_idx: PrintedCaseIndex | None,
) -> dict[str, Any]:
    res = recover_case(value, full_idx, owned=owned_idx)
    if "unresolved" not in res:
        return res
    if ptr.endswith("/contactName") and "; " in value:
        parts = value.split("; ")
        recovered = []
        for part in parts:
            sub = recover_case(part, full_idx, owned=owned_idx)
            if "unresolved" in sub:
                return res
            recovered.append(sub["value"])
        return {"value": "; ".join(recovered), "method": "semicolon_contact_parts"}
    return res


def apply_pass_a2_printed_casing(
    target: dict[str, Any],
    pages: Sequence[Mapping[str, Any]],
    *,
    owned_scopes: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[TrustFlag]]:
    """Apply R33 Pass A2 in-place: recover exact verbatim printed casing on the 12 literal fields.

    Returns `(edits, reject_flags)` — fails closed if casing recovery is ambiguous or mutates
    non-casing content.
    """
    full_text = "\n".join(
        str(reg.get("text") or "") for pg in pages for reg in (pg.get("regions") or [])
    )
    full_idx = PrintedCaseIndex(full_text)
    col_idx: PrintedCaseIndex | None = None
    edits: list[dict[str, Any]] = []
    flags: list[TrustFlag] = []

    for ptr, before in list(_iter_12_literal_fields(target)):
        owned_txt = owned_scopes.get(ptr) if owned_scopes else None
        owned_idx = PrintedCaseIndex(owned_txt) if owned_txt else None
        res = _recover_case_with_semicolon(ptr, before, full_idx, owned_idx)
        if "unresolved" in res:
            if col_idx is None:
                col_idx = PrintedCaseIndex(_column_grouped_text(pages))
            res = _recover_case_with_semicolon(ptr, before, col_idx, owned_idx)
        if "unresolved" in res and owned_idx is not None:
            # Handle multi-variant printed casing on repeated port/vessel mentions cleanly:
            # if owned scope had a single unambiguous variant, take it.
            ovars = owned_idx.variants(before)
            if len(ovars) == 1:
                res = {"value": ovars[0], "method": "owned_single_variant"}
        if "unresolved" in res:
            # Try exact first-printed occurrence if full_idx had multiple case variants (e.g.
            # header Title Case + footer UPPERCASE) and no owned_scope disambiguated it.
            fvars = full_idx.variants(before)
            if len(fvars) >= 2:
                # Pick the variant appearing earliest in document text (primary upper box)
                earliest = min(
                    fvars,
                    key=lambda v: full_text.find(v) if full_text.find(v) >= 0 else 10**9,
                )
                res = {"value": earliest, "method": "earliest_printed_variant"}
            else:
                flags.append(TrustFlag("reject", "unresolved_casing", f"{ptr}={before!r}"))
                continue
        after = str(res["value"])
        if case_key(after) != case_key(before):
            flags.append(
                TrustFlag("reject", "casing_content_drift", f"{ptr}: {before!r}->{after!r}")
            )
            continue
        if after != before:
            _assign_ptr(target, ptr, after)
            edits.append(
                {
                    "path": ptr,
                    "before": before,
                    "after": after,
                    "method": str(res.get("method", "unknown")),
                }
            )
    return edits, flags


def extract_owned_casing_scopes(
    rendered: Mapping[str, Any],
    candidate: Mapping[str, Any] | None = None,
    overlay: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Build per-pointer owned OCR text passages from `rendered.proof` + `candidate.proof.edits`."""
    if not candidate or "proof" not in candidate or "edits" not in candidate["proof"]:
        return {}
    paths: dict[str, set[str]] = {}
    for edit in candidate["proof"]["edits"]:
        owner_key = f"{edit['key']}@{edit['byteStart']}:{edit['byteEnd']}"
        for tp in edit.get("targetPaths") or []:
            cleaned = str(tp).removeprefix("documentPatch.")
            ptr = "/" + re.sub(r"\[(\d+)\]", r".\1", cleaned).replace(".", "/")
            paths.setdefault(owner_key, set()).add(ptr)
    if overlay:
        for extra in overlay.get("extras") or []:
            owner_key = extra.get("owner")
            if not owner_key:
                continue
            if "target" in extra:
                paths.setdefault(str(owner_key), set()).add(str(extra["target"]))
            elif owner_key == "paddle:delivery_locality":
                paths.setdefault(str(owner_key), set()).add("/route/placeOfDelivery/name")

    refs: dict[str, set[tuple[int, int]]] = {}
    for receipt in rendered.get("proof") or []:
        owner = str(receipt["owner"]).split(":frame:")[0]
        for ptr in paths.get(owner, ()):
            refs.setdefault(ptr, set()).update(
                (int(s["page"]), int(s["region"])) for s in receipt.get("spans") or []
            )

    scopes: dict[str, str] = {}
    for ptr, owned in refs.items():
        items: list[tuple[int, int, str]] = []
        for page in (rendered.get("geometry") or {}).get("pages") or []:
            pi = int(page["page"])
            for block in page.get("blocks") or []:
                src_regs = [
                    int(r) for r in block.get("sourceRegions") or [] if (pi, int(r)) in owned
                ]
                if not src_regs:
                    continue
                min_r = min(src_regs)
                for frag in block.get("physicalFragments") or []:
                    items.append((pi, min_r, str(frag["text"])))
        if items:
            items.sort(key=lambda t: (t[0], t[1]))
            scopes[ptr] = "\n".join(t[2] for t in items)
    return scopes


def normalize_native_target_to_r34_parity(
    base_target: Mapping[str, Any],
    pages: Sequence[Mapping[str, Any]],
    raw_text: str,
    *,
    rendered: Mapping[str, Any] | None = None,
    candidate: Mapping[str, Any] | None = None,
    overlay: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[TrustFlag]]:
    """Apply Pass A1 (declared totals) + Pass A2 (12-field printed casing) on a copied target."""
    tgt = copy.deepcopy(dict(base_target))
    a1_edits = apply_pass_a1_declared_totals(tgt, raw_text)
    owned_scopes = (
        extract_owned_casing_scopes(rendered, candidate=candidate, overlay=overlay)
        if rendered is not None
        else {}
    )
    a2_edits, a2_flags = apply_pass_a2_printed_casing(tgt, pages, owned_scopes=owned_scopes)
    meta = {
        "a1_totals_edits": a1_edits,
        "a2_casing_edits": a2_edits,
    }
    return tgt, meta, a2_flags
