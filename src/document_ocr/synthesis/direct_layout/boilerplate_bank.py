"""Mine a strictly anonymized real carrier boilerplate, caption, and distractor bank.

Excludes every document belonging to validation or the locked Gate-2 unseen-layout
holdout clusters so mined boilerplate never leaks evaluation layouts.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

_HAS_PRIVATE_DIGIT_RUN = re.compile(r"\b[A-Z]{4}\s?\d{7}\b|\d{5,}")
_EMAIL_OR_URL = re.compile(r"@|https?://|www\.", re.I)
_PHONE_LIKE = re.compile(r"\+?\d[\d\s\-().]{6,}\d")
_DATE_LIKE = re.compile(r"\b\d{1,2}[-/\.](?:\d{1,2}|[A-Z]{3})[-/\.]\d{2,4}\b", re.I)

_TITLE_RE = re.compile(
    r"\b(?:BILL\s+OF\s+LADING|SEA\s*WAYBILL|MULTIMODAL\s+TRANSPORT|COMBINED\s+TRANSPORT|"
    r"NON[- ]NEGOTIABLE|ORIGINAL|COPY|WAYBILL|SHORT\s+FORM)\b",
    re.I,
)
_PARTY_CAP_RE = re.compile(
    r"\b(?:SHIPPER|EXPORTER|CONSIGNEE|NOTIFY\s+PARTY|ALSO\s+NOTIFY|DELIVERY\s+AGENT|"
    r"FORWARDING\s+AGENT|FOR\s+DELIVERY\s+OF\s+GOODS)\b",
    re.I,
)
_ROUTE_CAP_RE = re.compile(
    r"\b(?:PORT\s+OF\s+LOADING|PORT\s+OF\s+DISCHARGE|PLACE\s+OF\s+RECEIPT|"
    r"PLACE\s+OF\s+DELIVERY|PRE[- ]CARRIAGE|OCEAN\s+VESSEL|VOYAGE|TRANSSHIPMENT|"
    r"FINAL\s+DESTINATION|BOOKING\s+NO|B/L\s+NO|DOCUMENT\s+NO)\b",
    re.I,
)
_TABLE_HDR_RE = re.compile(
    r"\b(?:MARKS\s*(?:&|AND)\s*NO|CONTAINER\s+NO|SEAL\s+NO|NO\.?\s*OF\s*PKGS|"
    r"DESCRIPTION\s+OF\s+GOODS|GROSS\s+WEIGHT|MEASUREMENT|KIND\s+OF\s+PACKAGES|"
    r"PARTICULARS\s+FURNISHED)\b",
    re.I,
)
_FREIGHT_RE = re.compile(
    r"\b(?:FREIGHT\s+PREPAID|FREIGHT\s+COLLECT|FREIGHT\s+PAYABLE|CHARGES|"
    r"OCEAN\s+FREIGHT|TERMINAL\s+HANDLING|THC|DEMURRAGE|DETENTION|FREE\s+TIME|"
    r"CY/CY|FCL/FCL|LCL/LCL|PREPAID\s+AT|PAYABLE\s+AT)\b",
    re.I,
)
_LEGAL_RE = re.compile(
    r"\b(?:RECEIVED\s+BY\s+THE\s+CARRIER|APPARENT\s+GOOD\s+ORDER|"
    r"IN\s+WITNESS\s+WHEREOF|TERMS\s+AND\s+CONDITIONS|MERCHANT|CARRIER\s+SHALL|"
    r"SHIPPER'?S\s+LOAD|SAID\s+TO\s+CONTAIN|WEIGHT,\s*MEASURE|CONTAINING\s+THE\s+GOODS|"
    r"JURISDICTION|LIMITATION\s+OF\s+LIABILITY|ACCOMPLISHED|STAND\s+VOID)\b",
    re.I,
)
_STAMP_RE = re.compile(
    r"^(?:ORIGINAL|COPY|NON[- ]NEGOTIABLE|SURRENDERED|TELEX\s+RELEASE|"
    r"EXPRESS\s+RELEASE|DRAFT|WAYBILL|CLEAN\s+ON\s+BOARD|SHIPPED\s+ON\s+BOARD)$",
    re.I,
)


class BoilerplateBank(BaseModel):
    """Categorized, anonymized real carrier captions, clauses, and distractors."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_doc_count: int = Field(ge=0)
    titles: tuple[str, ...] = ()
    party_captions: tuple[str, ...] = ()
    route_captions: tuple[str, ...] = ()
    table_headers: tuple[str, ...] = ()
    freight_distractors: tuple[str, ...] = ()
    legal_clauses: tuple[str, ...] = ()
    stamps: tuple[str, ...] = ()
    misc_boilerplate: tuple[str, ...] = ()
    height_quantiles_by_cat: dict[str, tuple[float, float]] = Field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BoilerplateBank:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def _is_safe_boilerplate_line(text: str) -> bool:
    """Reject any line carrying private identifiers, dates, emails, phones, or short noise."""

    cleaned = " ".join(text.split())
    if len(cleaned) < 4 or len(cleaned) > 130:
        return False
    if _HAS_PRIVATE_DIGIT_RUN.search(cleaned):
        return False
    if _EMAIL_OR_URL.search(cleaned) or _PHONE_LIKE.search(cleaned) or _DATE_LIKE.search(cleaned):
        return False
    # Must be predominantly alphabetic form/boilerplate text (not entity/serial codes).
    alpha = sum(ch.isalpha() for ch in cleaned)
    return not (alpha < 4 or alpha / len(cleaned) < 0.65)


def _categorize_line(text: str) -> str | None:
    if _STAMP_RE.fullmatch(text.strip()):
        return "stamps"
    if _TABLE_HDR_RE.search(text):
        return "table_headers"
    if _PARTY_CAP_RE.search(text) and len(text) <= 68:
        return "party_captions"
    if _ROUTE_CAP_RE.search(text) and len(text) <= 68:
        return "route_captions"
    if _FREIGHT_RE.search(text):
        return "freight_distractors"
    if _LEGAL_RE.search(text):
        return "legal_clauses"
    if _TITLE_RE.search(text) and len(text) <= 60:
        return "titles"
    return None


def mine_anonymized_boilerplate_bank(
    *,
    ocr_dir: Path,
    allowed_pdf_ids: set[str],
    min_doc_frequency: int = 3,
    max_per_category: int = 250,
) -> BoilerplateBank:
    """Mine strictly recurring, privacy-scrubbed form lines from leak-free PaddleOCRv6 docs.

    Requiring `min_doc_frequency >= 3` guarantees that one-off private shipper names,
    vessel names, or bespoke cargo text can never enter the boilerplate bank — only
    genuine recurring shipping-form captions, headers, stamps, and legal clauses survive.
    """

    import pyarrow.parquet as pq

    pages_tbl = pq.read_table(ocr_dir / "pages.parquet")
    lines_tbl = pq.read_table(ocr_dir / "lines.parquet")

    page_heights: dict[tuple[str, int], float] = {}
    for row in pages_tbl.to_pylist():
        did = row["document_id"]
        if did in allowed_pdf_ids:
            page_heights[(did, int(row["page_index"]))] = float(row["height"])

    # Track per-document unique normalized strings so one noisy doc can't inflate df.
    doc_seen: dict[str, set[str]] = {}
    df_counts: Counter[tuple[str, str]] = Counter()
    heights_by_cat: dict[str, list[float]] = {
        k: []
        for k in (
            "titles",
            "party_captions",
            "route_captions",
            "table_headers",
            "freight_distractors",
            "legal_clauses",
            "stamps",
            "misc_boilerplate",
        )
    }

    for did, pidx, txt, y1, y2 in zip(
        lines_tbl["document_id"].to_pylist(),
        lines_tbl["page_index"].to_pylist(),
        lines_tbl["text"].to_pylist(),
        lines_tbl["y1"].to_pylist(),
        lines_tbl["y2"].to_pylist(),
        strict=True,
    ):
        if did not in allowed_pdf_ids:
            continue
        ph = page_heights.get((did, int(pidx)))
        if not ph or ph <= 0:
            continue
        cleaned = " ".join(str(txt).split())
        if not _is_safe_boilerplate_line(cleaned):
            continue
        cat = _categorize_line(cleaned)
        if cat is None:
            # Recurring multi-word non-entity phrases still qualify as misc_boilerplate
            # only if they appear across >= max(min_doc_frequency, 5) documents.
            if len(cleaned) >= 12:
                cat = "misc_boilerplate"
            else:
                continue
        seen_for_doc = doc_seen.setdefault(did, set())
        key = f"{cat}:{cleaned}"
        if key not in seen_for_doc:
            seen_for_doc.add(key)
            df_counts[(cat, cleaned)] += 1
        h_norm = max(0.004, min(0.035, (float(y2) - float(y1)) / ph))
        heights_by_cat[cat].append(h_norm)

    buckets: dict[str, list[str]] = {k: [] for k in heights_by_cat}
    for (cat, line_txt), df in df_counts.most_common():
        req_df = max(min_doc_frequency, 5) if cat == "misc_boilerplate" else min_doc_frequency
        if df < req_df:
            continue
        if len(buckets[cat]) < max_per_category:
            buckets[cat].append(line_txt)

    height_quantiles: dict[str, tuple[float, float]] = {}
    for cat, hs in heights_by_cat.items():
        if hs:
            s = sorted(hs)
            n = len(s)
            height_quantiles[cat] = (
                round(s[int(0.15 * (n - 1))], 4),
                round(s[int(0.85 * (n - 1))], 4),
            )
        else:
            height_quantiles[cat] = (0.0075, 0.0115)

    return BoilerplateBank(
        source_doc_count=len(doc_seen),
        titles=tuple(buckets["titles"]),
        party_captions=tuple(buckets["party_captions"]),
        route_captions=tuple(buckets["route_captions"]),
        table_headers=tuple(buckets["table_headers"]),
        freight_distractors=tuple(buckets["freight_distractors"]),
        legal_clauses=tuple(buckets["legal_clauses"]),
        stamps=tuple(buckets["stamps"]),
        misc_boilerplate=tuple(buckets["misc_boilerplate"]),
        height_quantiles_by_cat=height_quantiles,
    )
