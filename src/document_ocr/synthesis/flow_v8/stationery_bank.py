"""Build validated fictional carrier stationery from a pinned, train-only source.

The offline path reprocesses a reviewed archive without a network call. The
authoring path binds per-profile prompt and source digests to cached responses
and requests zero data retention. The checks cover known contradictions and
lexical leaks. They do not prove every possible paraphrase or release term.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx

from document_ocr.synthesis.direct_layout.r35_llm_linguistics import _FORBIDDEN_BRAND_PATTERNS
from document_ocr.synthesis.flow_v8.clause_policy import asserts_shipment_state, revise_clause_bank
from document_ocr.synthesis.flow_v8.evidence_gate import _ORIG_CAPTION_RE
from document_ocr.synthesis.flow_v8.repro import derive_sub_rng
from document_ocr.synthesis.flow_v8.stationery import (
    _BILL_TYPE,
    CarrierStationeryProfile,
    CarrierTier,
    _sample_admin_style,
    load_stationery_bank,
    requires_document,
)
from document_ocr.synthesis.vector_pdf.renderer import (
    is_winansi_encodable,
    normalize_winansi_text,
)

_PROVIDER = {"data_collection": "deny", "zdr": True}
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_STATIONERY_MODEL = "deepseek/deepseek-v4.1-flash-1214"
STATIONERY_BANK_SCHEMA_VERSION = "layer1c_arm2plus_v2"
_ARCHIVE_SHA256 = "c0c82463f59aeabd46b3c3a03e51688bfe6cde43aecb997c2e43a5ac68cf6840"
# The ordered, manually screened list prevents miner or normalization
# drift from disclosing a newly admitted OCR fragment to an external model.
_IDIOM_SHA256 = "b1a1dd3aa5825442b05524467e9500840b8442e5f645b0a200b1ddfdf379e109"
_TRAIN_SHA256 = "ad917e7b5fbbe3e30be5dd7eae580a187d57d3df26620c2be115bc43cf23f07e"

CORE_CAPTION_ROLES: tuple[str, ...] = (
    "shipper",
    "consignee",
    "notify",
    "also_notify",
    "forwarding_agent",
    "delivery_agent",
    "bl_number",
    "booking_ref",
    "export_refs",
    "consignee_ref",
    "service_contract",
    "scac_code",
    "other_ref_box",
    "other_route_box",
    "pre_carriage",
    "place_receipt",
    "vessel_voyage",
    "vessel_only",
    "voyage_only",
    "port_loading",
    "port_discharge",
    "place_delivery",
    "final_dest",
    "movement_or_service_type",
    "carrier_receipt",
    "declared_value",
    "freight_charges",
    "freight_payable",
    "freight_totals",
    "num_originals",
    "issue_place_date",
    "place_of_issue",
    "date_of_issue",
    "sob_stamp",
    "signature",
    "page_number",
)

CARGO_COLUMN_FUNCTIONS: tuple[str, ...] = (
    "marks_and_container",
    "container_id",
    "seal_number",
    "packages",
    "hm_flag",
    "description",
    "marks_packages_description",
    "gross_weight",
    "tare_weight",
    "measurement",
    "weight_and_measurement",
)

FREIGHT_COLUMN_FUNCTIONS: tuple[str, ...] = (
    "charge_code",
    "charge_description",
    "basis_or_rate",
    "basis",
    "rate",
    "currency",
    "prepaid",
    "collect",
    "amount",
)

MULTIMODAL_ROUTE_ROLES: frozenset[str] = frozenset(
    {"pre_carriage", "place_receipt", "place_delivery", "final_dest"}
)

UPPER_QUOTE_ELIGIBLE_ROLES: frozenset[str] = frozenset({"shipper", "consignee", "notify"})

# Semantic descriptions given to DeepSeek so internal schema keys like `other_ref_box` or
# `other_route_box` NEVER leak literally onto generated paper stationery!
ROLE_SEMANTIC_GUIDE: Mapping[str, str] = {
    "shipper": "Shipper / Exporter / Consignor party box",
    "consignee": "Consignee party box (negotiable qualifier only when is_sea_waybill=false)",
    "notify": "Primary Notify Party box",
    "also_notify": "Second / Also Notify Party box",
    "forwarding_agent": "Forwarding Agent & References box",
    "delivery_agent": "Destination / Cargo Release / Delivery Agent box",
    "bl_number": "Bill of Lading No. (or Sea Waybill No. when is_sea_waybill=true)",
    "booking_ref": "Carrier Booking Number box",
    "export_refs": "Export References / Shipper's Reference box",
    "consignee_ref": "Consignee / Customer / Importer Reference box",
    "service_contract": "Service Contract / Tariff / Rate Agreement No. box",
    "scac_code": "Carrier SCAC Code box, always include SCAC in both captions",
    "other_ref_box": (
        "Additional reference box (use real maritime labels such as 'Export References', "
        "'Shipper's Reference', 'Carrier References', 'Forwarding References'. Never use "
        "a routing, origin or contract prompt or the words 'Other Reference')"
    ),
    "other_route_box": (
        "Additional routing / export instruction box (use real maritime labels such as "
        "'Domestic Routing / Export Instructions', 'Point and Country of Origin of Goods', "
        "'Forwarding Instructions', 'Inland Routing', 'Transshipment Port' — NEVER use the "
        "words 'Other Routing' or 'Other Route')"
    ),
    "pre_carriage": "Pre-Carriage by feeder/inland carrier box (multimodal)",
    "place_receipt": "Place of Receipt by pre-carrier box (multimodal)",
    "vessel_voyage": "Combined Ocean Vessel / Voyage No. box",
    "vessel_only": "Ocean Vessel box",
    "voyage_only": "Voyage No. box",
    "port_loading": "Port of Loading box",
    "port_discharge": "Port of Discharge box",
    "place_delivery": "Place of Delivery by on-carrier box (multimodal)",
    "final_dest": "Final Destination / Onward Routing box (multimodal)",
    "movement_or_service_type": "Type of Movement / Service Mode / Traffic Mode box",
    "carrier_receipt": "Carrier's Receipt / Total Containers or Packages Received box",
    "declared_value": "Shipper's Declared Value / Ad Valorem box",
    "freight_charges": "Freight & Charges schedule box",
    "freight_payable": "Freight Payable At box",
    "freight_totals": "Total Freight / Prepaid & Collect summary box",
    "num_originals": (
        "Number of Original Bills of Lading issued box — MUST include 'No. of Orig', "
        "'Number of Original', 'Originals Issued', or 'Original B/L'; NEVER include a "
        "hardcoded count or '(None Issued)'"
    ),
    "issue_place_date": "Place and Date of Issue box",
    "place_of_issue": "Place of Issue box",
    "date_of_issue": "Date of Issue box",
    "sob_stamp": "Shipped on Board / Laden on Board date box",
    "signature": "Carrier / Agent Signature & Execution box",
    "page_number": "Page / Sheet number box (never prefixed with a box number)",
}

# Strict banlist for real cities/ports/countries/courts, URLs/emails/phones, extra real ocean
# carriers, and non-English bilingual tokens (NEVER ban ordinary English words like "one" or "limited").
STRICT_SCRUB_RE = re.compile(
    r"(?:@|www\.|https?://|\.com\b|\.net\b|\.org\b|\+\d|\d{5,}|"
    r"\b(?:MARSEILLE|LONDON|HAMBURG|ROTTERDAM|SINGAPORE|DUBAI|SHANGHAI|HONG\s+KONG|NEW\s+YORK|"
    r"GENOA|ANTWERP|ISTANBUL|IZMIR|MERSIN|ALEXANDRIA|DAMIETTA|PORT\s+SAID|JEBEL\s+ALI|"
    r"TOKYO|BUSAN|TAIPEI|PIRAEUS|VALENCIA|BREMEN|BREMERHAVEN|FELIXSTOWE|SOUTHAMPTON|"
    r"GENEVA|ZURICH|OSLO|COPENHAGEN|GOTHENBURG|SYDNEY|MELBOURNE|MUMBAI|KARACHI|JEDDAH|"
    r"TURKEY|TURKISH|CHINA|CHINESE|GERMANY|GERMAN|FRANCE|FRENCH|ENGLISH|UNITED\s+STATES|"
    r"UNITED\s+KINGDOM|BRITAIN|BRITISH|SWITZERLAND|SWISS|NETHERLANDS|DUTCH|JAPAN|JAPANESE|"
    r"KOREA|KOREAN|INDIA|INDIAN|EGYPT|EGYPTIAN|UAE|EMIRATES|AMERICAN|EUROPEAN\s+UNION|"
    r"CMA\s*CGM|HAPAG[\s-]+LLOYD|MEDLOG|TURKON|ARKAS|KMTC|SITC|TS\s+LINES|HEUNG[\s-]A|"
    r"SINOKOR|UNIFEEDER|X-PRESS|EMIRATES\s+SHIPPING|UASC|GOLD\s+STAR|MILAHA|"
    r"MAERSK|SEALAND|SAFMARINE|MSC\b|COSCO|OOCL|EVERGREEN|YANG\s+MING|WAN\s+HAI|ZIM\b|HMM\b|"
    r"PIL\b|KLINE|K-LINE|MOL\b|NYK\b|APL\b|ANL\b|CNC\b|MATSON|CROWLEY|ACL\b|GRIMALDI|"
    r"KUEHNE|SCHENKER|EXPEDITORS|BOLLORE|CEVA|PANALPINA|DAMCO|DHL|DSV\b|GEODIS|NIPPON\s+EXPRESS|"
    r"TESLIM|YERI|ALICI|GONDERICI|GEMI|LIMAN|NAVLUN|YUKLETEN|REFERANSI|KONSIMENTO|TASIMA)\b)",
    re.IGNORECASE,
)

# Reject literal corporate entities in inspiration and authored form text.
_REAL_TRAIN_ENTITY_RE = re.compile(
    r"\b(?:LTD\.?|LLC|GMBH|INC\.?|CORP\.?|S\.A\.|B\.V\.|PTE\.?|SDN\.?|BHD\.?|FZE|FZCO)\b",
    re.IGNORECASE,
)

# Forbidden negotiability / surrender wording on Sea Waybills
SWB_SURRENDER_RE = re.compile(
    r"(?:ONE\s+(?:DULY\s+ENDORSED\s+)?ORIGINAL\s+(?:BILL\s+OF\s+LADING|B/L)|"
    r"CONSIGNED\s+['\"]?TO\s+ORDER|IF\s+['\"]?TO\s+ORDER|NEGOTIABLE\s+UNLESS|"
    r"OR\s+ORDER\b|\bTO\s+ORDER\b)",
    re.IGNORECASE,
)

# Formulaic synthetic tells & leaked schema names banned across ALL stationery text
FORMULAIC_BAN_RE = re.compile(
    r"(?:IF\s+ORDER\s+SO\s+INDICATE|FILE\s+NO\.?:|DOC\s+REF:|"
    r"COMPLETE\s+NAME\s+AND\s+ADDRESS|"
    r"\bOTHER\s+(?:REF(?:ERENCE)?S?|ROUT(?:E|ING))\b)",
    re.IGNORECASE,
)

# Hardcoded original B/L counts inside preprinted stationery (contradicts Clerk's `numberOfOriginals`!)
_COUNT = r"(?:\d+(?:/\d+)?|ZERO|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|NONE|NIL)"
_HARDCODED_ORIG_COUNT_RE = re.compile(
    rf"(?:\b(?:ZERO|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|\d+(?:/\d+)?)\b[\])]?\s+"
    rf"(?:SIGNED\s+|NEGOTIABLE\s+)?ORIGINALS?\b|"
    rf"\bNONE\s+ISSUED\b|\bNO\s+ORIGINALS?\s+ISSUED\b|"
    rf"\bONE\s+ORIGINAL(?:\s+BILL OF LADING)?\s+(?:IS\s+|WAS\s+)?ISSUED\b|"
    rf"\b(?:SIGNED|ISSUED)\s+ONE\s+ORIGINAL\b|"
    rf"\bORIG(?:INALS?)?\b(?:\s+(?:BILLS? OF LADING|B/LS?|ISSUED))*[.\s:=\-\[(]+{_COUNT}\b)",
    re.IGNORECASE,
)

_LEADING_BOX_NUM_RE = re.compile(r"^\(?(\d{1,2})[.)]\s*")
_CARRIER_CLAUSE_NUM_RE = re.compile(
    r"(?:^\d{2,3}\.\s|\bclause\s+\d+\s*(?:\(\d+\))?|\bUS\$\s*\d+|\b120\s+days\b|\b10\s+hours\b)",
    re.IGNORECASE,
)

_REGIONAL_STYLES: tuple[str, ...] = (
    "Northern European liner",
    "Mediterranean container line",
    "East Asian deep-sea carrier",
    "Southeast Asian feeder & regional line",
    "Middle Eastern Gulf shipping agency",
    "North American intermodal carrier",
    "Nordic specialized cargo line",
    "Commonwealth NVOCC forwarder",
)

_SYSTEM_PROMPT_ARM2PLUS = (
    "You are an expert maritime shipping forms designer authoring 100% original, "
    "ultra-realistic preprinted paper stationery for a fictional ocean carrier or NVOCC "
    "Bill of Lading / Sea Waybill.\n"
    "\n"
    "You will receive a JSON directive specifying carrier_tier, regional_style, "
    "document_type, is_sea_waybill, target_casing, use_numbered_boxes, "
    "want_multimodal_asterisks, want_quoted_qualifiers, allow_address_parenthetical, "
    "allow_exporter_in_shipper, trailing_colon_style, title_subtitle_style, "
    "shipper_label_style, consignee_label_style, notify_label_style, delivery_agent_style, "
    "vessel_voyage_style, bl_number_style, booking_label_style, forwarding_agent_style, "
    "movement_style, scac_style, other_route_box_style, marks_col_style, "
    "packages_col_style, description_col_style, measurement_col_style, "
    "want_middle_particulars, target_n_cargo_footer_clauses, a semantic guide for every "
    "role key, and freshly rotated generic `style_inspiration_examples`.\n"
    "\n"
    "Author ONE coherent fictional carrier's printed blank stationery matching EVERY "
    "directive:\n"
    "1. **Dual Captions (`role_captions` AND `short_role_captions`)**:\n"
    "   - `role_captions`: natural preprinted box caption for every listed role in "
    "`roles_guide`, following `target_casing` (`upper`, `title`, or `mixed_sentence` where "
    "main nouns are capitalized and parenthetical notes use natural sentence case).\n"
    "   - `short_role_captions`: crisp compact caption (`<= 22 chars`) for every listed "
    "role in the SAME carrier voice and casing, used automatically on narrow or inline "
    "boxes.\n"
    "   - **Concise Real-B/L Party Captions**: Follow `shipper_label_style`, "
    "`consignee_label_style`, `notify_label_style`, and `delivery_agent_style` faithfully! "
    "NEVER use the cliché `(Complete name and address)`; only use `(Name and Address)` when "
    "`allow_address_parenthetical=true`!\n"
    "   - **Follow Every Style Directive Faithfully (No Monoculture!)**:\n"
    "     - Follow `title_subtitle_style` cleanly (including authentic phrases like "
    "`Multimodal Transport`, `To be used also as Port-to-Port or Multimodal Transport`, "
    "`Original`, etc. when directed!).\n"
    "     - Follow `vessel_voyage_style` (prefer full words like `Vessel and Voyage`, "
    "`Vessel Name & Voyage`, `Ocean Vessel - Voyage Number`, `Intended Vessel`, `Vessel "
    "Name` — AVOID overusing dotted `Voy. No.`!).\n"
    "     - Follow `notify_label_style`, `delivery_agent_style`, `movement_style` (do NOT "
    "default every form to `Movement Type`!), `bl_number_style`, `booking_label_style`, "
    "`forwarding_agent_style`, `scac_style`, `other_route_box_style` (NEVER output `Other "
    "Reference`, `Other Routing`, or `Other Route`!), `marks_col_style`, "
    "`packages_col_style`, `description_col_style` (include `(Said to Contain)` when "
    "directed!), and `measurement_col_style` (prefer `Measurement` / `Measurement (CBM)` "
    "over `Volume`!).\n"
    "     - Match the exact abbreviation style (`No.` / `Nos.` / `Pkgs.` vs `Number` / "
    "`Numbers` / `Packages`) given in `bl_number_style`, `booking_label_style`, "
    "`marks_col_style`, and `packages_col_style`! Omit filler `the` from short box captions "
    "(`Place of Receipt by Pre-Carrier`, `Particulars Furnished by Shipper`), and use "
    "natural `and` alongside `-` and `/` as directed.\n"
    "   - Keep \"References\", \"Export References\", \"Shipper's Ref.\" and \"Carrier's Ref.\" "
    "intact in compact captions. Do not shorten to \"Refs\".\n"
    "   - Both original-count captions must follow the instrument-specific num_originals "
    "guide. Never prefill the count. Keep the document name consistent in every full and "
    "short caption and notice.\n"
    "2. **Exact Punctuation, Length & Box-Numbering Discipline**:\n"
    "   - Keep EVERY string complete and well within strict length budgets (NEVER mid-word "
    "cutoffs!): `role_captions <= 86 chars`, `short_role_captions <= 22 chars`, "
    "`title_subtitle <= 86 chars` (short crisp subtitle!), `multimodal_asterisk_footnote <= "
    "150 chars`, `middle_particulars_clause <= 180 chars`, `cargo_footer_clauses <= 230 "
    "chars`, `cover_legal_clauses <= 390 chars`.\n"
    "   - If `trailing_colon_style=true`: end plain full-word labels (ones NOT ending in "
    "`.`, `)`, or `No`) such as `Shipper:`, `Consignee:`, `Notify Party:`, `For delivery of "
    "goods please apply to:` with a colon `:` (NEVER produce `.:` or `No:`!).\n"
    "   - If `use_numbered_boxes=true`: prefix core cover captions with authentic "
    "sequential box numbers `1.` through `16.` ONLY (NEVER `> 16`, NEVER duplicate numbers, "
    "NEVER number `page_number`!). Keep `short_role_captions` concise (`<= 22 chars`).\n"
    "   - If `use_numbered_boxes=false`: NEVER start ANY caption with a number (`1.`, "
    "`(2)`, etc.).\n"
    "   - If `want_multimodal_asterisks=true`: mark at least 2 of (`pre_carriage`, "
    "`place_receipt`, `place_delivery`, `final_dest`) with `*` in BOTH `role_captions` AND "
    "`short_role_captions`, AND supply a concise matching `multimodal_asterisk_footnote` "
    "(`<= 150 chars`) starting with `*`. If `false`: omit `*` from ALL captions "
    "(`role_captions` and `short_role_captions`) and set `multimodal_asterisk_footnote: "
    "null`.\n"
    "   - If `want_quoted_qualifiers=true` AND `is_sea_waybill=false`: naturally include "
    "straight double quotes `\"` in 1-2 upper captions (`consignee`, `shipper`, or "
    "`title_subtitle`, e.g. `Consignee (Not negotiable unless consigned \"To Order\")`, "
    "`Shipper (As principal where \"c/o\" is used)`, or `\"Port-to-Port\" or \"Combined "
    "Transport\"`). If `false`, omit `\"` from all captions and `title_subtitle`.\n"
    "   - Avoid `.:` or `No:` anywhere.\n"
    "3. **Rich Middle-Band & Lower-Cargo Preprinted Furniture**:\n"
    "   - If `want_middle_particulars=true`: author an original sentence-case "
    "`middle_particulars_clause` (70-175 chars). Else set `null`.\n"
    "   - Supply exactly `target_n_cargo_footer_clauses` (1-3) concise preprinted clauses "
    "on different maritime subjects. Avoid repeating a warranty, shipping declaration or "
    "legal formula. Never invent shipment-specific facts, cargo types, weights, currency "
    "rates or original counts.\n"
    "4. **Original Face Legal Paragraphs**:\n"
    "   - Never assert a shipment status on a blank document. Leave freight payment and "
    "shipped-on-board decisions to the clerk. Conditional carriage terms and column "
    "headings may refer to them.\n"
    "   - Author 2-3 `cover_legal_clauses` starting with a carrier receipt and a separate "
    "execution statement, 5-6 distinct `extra_cover_clauses`, and 3 concise "
    "`micro_legal_notices`. Keep release terms conditional on the instrument. A sea waybill "
    "must never depend on presentation, endorsement or surrender of an original.\n"
    "   - Follow admin_ref_style exactly. Provide all cargo and freight column headings, "
    "keyed by their listed functions. Never assume a measurement unit.\n"
    "\n"
    "Return ONLY one strict JSON object with keys:\n"
    "caption_casing, use_numbered_boxes, title_subtitle, multimodal_asterisk_footnote, "
    "admin_ref_style, role_captions, short_role_captions, cargo_column_titles, "
    "freight_column_titles, middle_particulars_clause, cargo_footer_clauses, "
    "cover_legal_clauses, extra_cover_clauses, micro_legal_notices.\n"
    "\n"
    "Hard rules:\n"
    "- ZERO real ocean carriers, forwarders, ports, cities, countries, nationalities, or "
    "courts.\n"
    "- Strict ASCII characters only (straight `\"` and `-`, no smart quotes, no non-ASCII).\n"
    "- ZERO negotiable / \"To Order\" / surrender of original B/L language anywhere when "
    "`is_sea_waybill=true`.\n"
    "- NEVER use \"IF ORDER SO INDICATE\", \"FILE NO.:\", \"DOC REF:\", \"Other Reference\", or "
    "\"Other Routing\"."
)


@dataclass(frozen=True, slots=True)
class StationeryBankBuildResult:
    """Summary receipt for a completed Layer 1C Arm 2+ stationery bank build."""

    out_path: Path
    manifest_path: Path
    bank_sha256: str
    n_profiles: int
    n_cached: int
    n_generated_new: int
    api_calls: int
    retries: int
    dedup_rejects: int
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_cost_usd: float
    wall_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": STATIONERY_BANK_SCHEMA_VERSION,
            "out_path": str(self.out_path),
            "manifest_path": str(self.manifest_path),
            "bank_sha256": self.bank_sha256,
            "n_profiles": self.n_profiles,
            "n_cached": self.n_cached,
            "n_generated_new": self.n_generated_new,
            "api_calls": self.api_calls,
            "retries": self.retries,
            "dedup_rejects": self.dedup_rejects,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "cost_per_profile_usd": round(self.total_cost_usd / max(1, self.n_profiles), 6),
            "wall_seconds": round(self.wall_seconds, 2),
        }


def _clean_winansi(text: str) -> str:
    return re.sub(r"\s+", " ", normalize_winansi_text(str(text or ""))).strip()


def _content_digest(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_openrouter_api_key(repo_root: Path) -> str:
    env_p = repo_root / ".env"
    if env_p.is_file():
        for ln in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = ln.strip()
            if s.startswith("OPENROUTER_API_KEY="):
                val = s.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY not found in .env or environment")
    return key


def _extract_json_dict(raw: str) -> dict[str, Any]:
    s = str(raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    i = s.find("{")
    j = s.rfind("}")
    if i < 0 or j <= i:
        raise ValueError(f"No JSON object found in model output: {s[:180]!r}")
    obj = json.loads(s[i : j + 1])
    if not isinstance(obj, dict):
        raise ValueError("Top-level JSON must be an object")
    return obj


def _prose_shingles(profile: CarrierStationeryProfile) -> frozenset[str]:
    """Compute 3-word lexical shingles across preprinted prose for bank deduplication."""
    chunks = [
        profile.middle_particulars_clause or "",
        *profile.cargo_footer_clauses,
        *profile.cover_legal_clauses,
        *profile.extra_cover_clauses,
    ]
    toks = re.findall(r"[a-z]+", " ".join(chunks).lower())
    if len(toks) < 3:
        return frozenset(toks)
    return frozenset(f"{toks[i]}_{toks[i + 1]}_{toks[i + 2]}" for i in range(len(toks) - 2))


def compute_profile_prose_jaccard(
    a: frozenset[str],
    b: frozenset[str],
) -> float:
    """Return exact Jaccard similarity between two profile prose shingle sets."""
    if not a and not b:
        return 0.0
    union = len(a | b)
    return (len(a & b) / union) if union > 0 else 0.0


def mine_clean_real_train_idioms(real_train_path: Path) -> dict[str, tuple[str, ...]]:
    """Mine strictly scrubbed generic caption idioms from `real-train.jsonl` (TRAIN ONLY).

    Verify the approved source bytes even if an evaluation file has been renamed.
    """
    low_name = real_train_path.name.lower()
    if "val" in low_name or "ext" in low_name or "test" in low_name:
        raise ValueError(
            f"Anti-leakage violation: real-train idiom miner refuses non-train file {real_train_path}"
        )
    if not real_train_path.is_file():
        raise FileNotFoundError(f"Missing real-train source for idiom mining: {real_train_path}")

    if _sha256_file(real_train_path) != _TRAIN_SHA256:
        raise ValueError("Anti-leakage violation: unverified train source digest")

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", s.lower())

    def _collect_tgt(obj: Any, out: list[str]) -> None:
        if isinstance(obj, str):
            n = _norm(obj)
            if len(n) >= 4:
                out.append(n)
        elif isinstance(obj, Mapping):
            for v in obj.values():
                _collect_tgt(v, out)
        elif isinstance(obj, Sequence) and not isinstance(obj, (bytes, bytearray)):
            for v in obj:
                _collect_tgt(v, out)

    def _is_clean_idiom(raw: str) -> bool:
        if not raw or not is_winansi_encodable(raw):
            return False
        # Strict printable ASCII for inspiration idioms (blocks Turkish/bilingual `Yükleten` etc.)
        if not all(32 <= ord(ch) <= 126 for ch in raw):
            return False
        s = _clean_winansi(raw)
        if len(s) < 4 or len(s) > 84:
            return False
        if (
            STRICT_SCRUB_RE.search(s)
            or _REAL_TRAIN_ENTITY_RE.search(s)
            or _CARRIER_CLAUSE_NUM_RE.search(s)
            or FORMULAIC_BAN_RE.search(s)
        ):
            return False
        if any(pat.search(s) for pat in _FORBIDDEN_BRAND_PATTERNS):
            return False
        if re.search(r"[~`|\\^<>=\[\]{}]", s):
            return False
        if s.count("(") != s.count(")") or s.count('"') % 2 != 0:
            return False
        return not re.search(r"\(\d+\)", s)

    pools: dict[str, Counter[str]] = {
        k: Counter()
        for k in (
            "shipper",
            "consignee_bl",
            "consignee_swb",
            "notify",
            "forwarding_agent",
            "delivery_agent",
            "bl_number",
            "bl_number_swb",
            "booking_ref",
            "export_refs",
            "route",
            "num_originals",
        )
    }

    with real_train_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            row = json.loads(ln)
            p0 = (row.get("pages") or [{}])[0]
            hp = float(p0.get("height") or 1.0)
            tgt_norms: list[str] = []
            _collect_tgt(row.get("target") or {}, tgt_norms)
            for rg in p0.get("regions") or []:
                raw = str(rg.get("text") or "")
                if not _is_clean_idiom(raw):
                    continue
                t = _clean_winansi(raw)
                tn = _norm(t)
                if any(len(tn) >= 4 and (tn in ts or ts in tn) for ts in tgt_norms):
                    continue
                bb = rg.get("bbox") or rg.get("box") or [0, 0, 0, 0]
                yc = 0.5 * (float(bb[1]) + float(bb[3]))
                if yc > 1.5:
                    yc /= max(1.0, hp)
                up = t.upper()
                if yc <= 0.52:
                    if (
                        re.match(r"^(?:\d{1,2}\.\s*)?(?:SHIPPER|EXPORTER|CONSIGNOR)\b", up)
                        and "PARTICULAR" not in up
                        and "LOAD" not in up
                        and "REF" not in up
                        and "DESCRIPTION" not in up
                        and "REGISTRATION" not in up
                        and "TAX" not in up
                        and "VAT" not in up
                        and "CODE" not in up
                    ):
                        pools["shipper"][t] += 1
                    elif (
                        re.match(r"^(?:\d{1,2}\.\s*)?CONSIGNEE\b", up)
                        and "REF" not in up
                        and "TAX" not in up
                        and "VAT" not in up
                    ):
                        pools["consignee_bl"][t] += 1
                        if not SWB_SURRENDER_RE.search(t):
                            pools["consignee_swb"][t] += 1
                    elif re.match(
                        r"^(?:\d{1,2}\.\s*)?(?:NOTIFY|1ST\s+NOTIFY|FIRST\s+NOTIFY)\b", up
                    ):
                        pools["notify"][t] += 1
                    elif re.match(r"^(?:\d{1,2}\.\s*)?FORWARDING\s+AGENT", up):
                        pools["forwarding_agent"][t] += 1
                    elif re.match(
                        r"^(?:FOR\s+DELIVERY|DELIVERY\s+AGENT|DESTINATION\s+AGENT|PLEASE\s+APPLY)",
                        up,
                    ):
                        pools["delivery_agent"][t] += 1
                    elif re.match(
                        r"^(?:\d{1,2}\.\s*)?(?:B/L|BILL\s+OF\s+LADING|DOCUMENT|TRANSPORT\s+DOCUMENT)\s*(?:NO\.?|NUMBER)$",
                        up,
                    ):
                        pools["bl_number"][t] += 1
                    elif re.match(
                        r"^(?:\d{1,2}\.\s*)?(?:SEA\s+WAYBILL|WAYBILL)\s*(?:NO\.?|NUMBER)$",
                        up,
                    ):
                        pools["bl_number_swb"][t] += 1
                    elif re.match(
                        r"^(?:\d{1,2}\.\s*)?(?:BOOKING\s*(?:NO\.?|NUMBER|REF\.?|REFERENCE)|B/N|BKG\.?\s*NO\.?)$",
                        up,
                    ):
                        pools["booking_ref"][t] += 1
                    elif re.match(
                        r"^(?:\d{1,2}\.\s*)?(?:EXPORT\s+REF|SHIPPER'?S\s+REF|DOMESTIC\s+ROUTING|POINT\s+AND\s+COUNTRY)",
                        up,
                    ):
                        pools["export_refs"][t] += 1
                    elif re.match(
                        r"^(?:\d{1,2}\.\s*)?\*?(?:PRE-?CARRIAGE|PLACE\s+OF\s+RECEIPT|PORT\s+OF\s+LOADING|PORT\s+OF\s+DISCHARGE|PLACE\s+OF\s+DELIVERY|FINAL\s+DESTINATION|OCEAN\s+VESSEL)",
                        up,
                    ):
                        pools["route"][t] += 1
                elif (
                    yc >= 0.65
                    and _ORIG_CAPTION_RE.search(t)
                    and not _HARDCODED_ORIG_COUNT_RE.search(t)
                    and not re.search(r"\b\d\s*$", t)
                    and "IN WITNESS" not in up
                ):
                    pools["num_originals"][t] += 1

    out: dict[str, tuple[str, ...]] = {}
    for k, cnt in pools.items():
        # Strip noisy trailing digits/ocr artefacts and keep count >= 2
        kept = tuple(t for t, c in cnt.most_common(24) if c >= 2)
        out[k] = kept
    return out


def validate_stationery_text(
    text: str,
    *,
    is_sea_waybill: bool,
    field_name: str,
    allow_hardcoded_orig_count: bool = False,
) -> list[str]:
    """Validate a single stationery string for leaks, SWB safety, and synthetic tells."""
    errs: list[str] = []
    if not text:
        return errs
    if not is_winansi_encodable(text) or not all(32 <= ord(ch) <= 126 for ch in text):
        errs.append(f"{field_name}: non-ASCII/non-WinAnsi characters in {text[:60]!r}")
    for pat in _FORBIDDEN_BRAND_PATTERNS:
        if pat.search(text):
            errs.append(f"{field_name}: real carrier leak ({pat.pattern})")
            break
    m_sc = STRICT_SCRUB_RE.search(text) or _REAL_TRAIN_ENTITY_RE.search(text)
    if m_sc:
        errs.append(
            f"{field_name}: forbidden entity/city/court ({m_sc.group(0)!r}) in {text[:60]!r}"
        )
    m_fb = FORMULAIC_BAN_RE.search(text)
    if m_fb:
        errs.append(f"{field_name}: banned cue ({m_fb.group(0)!r}) in {text[:60]!r}")
    # A payment column can be headed "Freight prepaid". The same string
    # in a legal notice would assert a fact independently of the shipment.
    if (
        field_name != "star_fn"
        and not field_name.startswith(("cap.", "short.", "cc.", "fc."))
        and asserts_shipment_state(text)
    ):
        errs.append(f"{field_name}: unsupported shipment assertion on a blank form")
    if is_sea_waybill and (SWB_SURRENDER_RE.search(text) or requires_document(text)):
        errs.append(f"{field_name}: SWB negotiability/surrender contradiction in {text[:60]!r}")
    if re.match(r"^(?:NAME AND ADDRESS|PAYEE|CONSIGNEE|SHIPPER)\s*:\s*[A-Z]", text, re.I):
        errs.append(f"{field_name}: caption contains a filled party or payee")
    if re.search(r"^\(?\d{1,2}[.)]\s+.+\s+\d{1,2}[.)]\s+", text):
        errs.append(f"{field_name}: multiple numbered fields merged")
    if (not allow_hardcoded_orig_count) and _HARDCODED_ORIG_COUNT_RE.search(text):
        errs.append(f"{field_name}: hardcoded original B/L count in {text[:60]!r}")
    if ".:" in text or re.search(r"\bNO:", text, re.IGNORECASE):
        errs.append(f"{field_name}: synthetic '.:' or 'No:' punctuation in {text[:60]!r}")
    return errs


_ADDRESS_PAREN_RE = re.compile(
    r"(?:complete\s+name\s+and\s+address|name\s+and\s+(?:full\s+|complete\s+)?address)",
    re.IGNORECASE,
)


def validate_and_parse_stationery_profile(
    obj: Mapping[str, Any],
    *,
    profile_id: str,
    carrier_tier: CarrierTier,
    is_sea_waybill: bool,
    provenance: str,
    directive: Mapping[str, Any] | None = None,
    expected_numbered_boxes: bool | None = None,
    expected_multimodal_asterisks: bool | None = None,
    expected_quoted_qualifiers: bool | None = None,
    expected_allow_address_parenthetical: bool | None = None,
    expected_allow_exporter: bool | None = None,
) -> tuple[CarrierStationeryProfile | None, list[str]]:
    """Strictly parse and validate one Arm 2+ stationery JSON object (zero silent truncation!)."""
    errs: list[str] = []
    if type(obj.get("use_numbered_boxes")) is not bool:
        return None, ["use_numbered_boxes must be boolean"]
    use_numbered = obj["use_numbered_boxes"]
    if expected_numbered_boxes is not None and use_numbered != expected_numbered_boxes:
        errs.append(
            f"use_numbered_boxes={use_numbered} does not match directive {expected_numbered_boxes}"
        )

    raw_caps = obj.get("role_captions")
    if not isinstance(raw_caps, Mapping) or len(raw_caps) < 20:
        return None, ["role_captions must be a dict containing all core roles (>= 20 entries)"]

    role_captions: dict[str, str] = {}
    for role in CORE_CAPTION_ROLES:
        raw_v = raw_caps.get(role)
        if not isinstance(raw_v, str) or not raw_v.strip():
            errs.append(f"role_captions missing required role {role!r}")
            continue
        cv = _clean_winansi(raw_v)
        if len(cv) > 108:
            errs.append(
                f"cap.{role}: exceeds 108 chars ({len(cv)} chars"
                "; shorten cleanly without truncation)"
            )
            continue
        errs.extend(
            validate_stationery_text(cv, is_sea_waybill=is_sea_waybill, field_name=f"cap.{role}")
        )
        if expected_allow_address_parenthetical is False and _ADDRESS_PAREN_RE.search(cv):
            errs.append(
                f"cap.{role}: remove '(complete) name and (full) address' when allow_address_parenthetical=false ({cv!r})"
            )
        if (
            expected_allow_exporter is False
            and role == "shipper"
            and re.search(r"\bexporter\b", cv, re.I)
        ):
            errs.append(
                f"cap.shipper: do not use 'Exporter' when allow_exporter_in_shipper=false ({cv!r})"
            )
        m_num = _LEADING_BOX_NUM_RE.match(cv)
        if m_num:
            num_val = int(m_num.group(1))
            if not use_numbered:
                errs.append(
                    f"cap.{role}: unexpected box number {num_val} when use_numbered_boxes=false"
                )
            elif num_val < 1 or num_val > 16:
                errs.append(f"cap.{role}: box number {num_val} exceeds allowed 1..16 range")
            elif role == "page_number":
                errs.append(f"cap.page_number: must not have leading box number ({cv!r})")
        role_captions[role] = cv

    # Dual compact captions (`short_role_captions`)
    raw_short = obj.get("short_role_captions")
    if not isinstance(raw_short, Mapping) or len(raw_short) < 16:
        errs.append("short_role_captions must be a dict covering core roles (>= 16 entries)")
        short_captions: dict[str, str] = {}
    else:
        short_captions = {}
        for role in CORE_CAPTION_ROLES:
            sv_raw = raw_short.get(role)
            if not isinstance(sv_raw, str) or not sv_raw.strip():
                continue
            sv = _clean_winansi(sv_raw)
            if len(sv) > 26:
                errs.append(f"short.{role}: exceeds 26 chars ({len(sv)} chars: {sv!r})")
                continue
            errs.extend(
                validate_stationery_text(
                    sv, is_sea_waybill=is_sea_waybill, field_name=f"short.{role}"
                )
            )
            m_sn = _LEADING_BOX_NUM_RE.match(sv)
            if m_sn and (not use_numbered or int(m_sn.group(1)) > 16 or role == "page_number"):
                errs.append(f"short.{role}: invalid box number in {sv!r}")
            short_captions[role] = sv

    # Strict `num_originals` Gate-0 compatibility on BOTH full and compact captions!
    orig_full = role_captions.get("num_originals", "")
    if orig_full and not _ORIG_CAPTION_RE.search(orig_full):
        errs.append(
            f"cap.num_originals ({orig_full!r}) must match Gate-0 originals pattern "
            "(e.g. 'No. of Original B/L', 'Number of Original B/Ls', 'Originals Issued')"
        )
    if (not is_sea_waybill) and "NON-NEGOTIABLE" in orig_full.upper():
        errs.append(
            f"cap.num_originals ({orig_full!r}) must not say NON-NEGOTIABLE on a Bill of Lading"
        )
    orig_short = short_captions.get("num_originals", "")
    if not orig_short:
        errs.append("short_role_captions missing required 'num_originals'")
    elif not _ORIG_CAPTION_RE.search(orig_short):
        errs.append(
            f"short.num_originals ({orig_short!r}) must also match Gate-0 originals pattern "
            "(e.g. 'Original B/Ls', 'Originals Issued', 'No. of Orig. B/L')"
        )

    # Multimodal asterisk & footnote alignment (strict length validation — ZERO silent mid-word slicing!)
    star_fn_raw = obj.get("multimodal_asterisk_footnote")
    star_fn = (
        _clean_winansi(star_fn_raw)
        if isinstance(star_fn_raw, str) and star_fn_raw.strip()
        else None
    )
    if star_fn:
        if len(star_fn) > 190:
            errs.append(
                f"multimodal_asterisk_footnote exceeds 190 chars ({len(star_fn)} chars"
                "; keep concise)"
            )
        errs.extend(
            validate_stationery_text(star_fn, is_sea_waybill=is_sea_waybill, field_name="star_fn")
        )
    mm_star_count = sum(1 for r in MULTIMODAL_ROUTE_ROLES if "*" in role_captions.get(r, ""))
    short_mm_star_count = sum(1 for r in MULTIMODAL_ROUTE_ROLES if "*" in short_captions.get(r, ""))
    any_star_count = sum(1 for v in role_captions.values() if "*" in v) + sum(
        1 for v in short_captions.values() if "*" in v
    )
    if expected_multimodal_asterisks is True:
        if mm_star_count < 2:
            errs.append(
                f"want_multimodal_asterisks=true requires '*' on >=2 multimodal route roles (got {mm_star_count})"
            )
        if short_captions and short_mm_star_count < 2:
            errs.append(
                f"want_multimodal_asterisks=true requires '*' on >=2 short_role_captions multimodal route roles (got {short_mm_star_count})"
            )
        if not star_fn or not star_fn.startswith("*"):
            errs.append(
                "want_multimodal_asterisks=true requires "
                "multimodal_asterisk_footnote starting with '*'"
            )
    elif expected_multimodal_asterisks is False:
        if any_star_count > 0:
            errs.append(
                f"want_multimodal_asterisks=false forbids '*' in captions (found {any_star_count})"
            )
        if star_fn is not None:
            errs.append(
                "want_multimodal_asterisks=false requires multimodal_asterisk_footnote=null"
            )

    # Quoted legal qualifier alignment (strict length validation — ZERO silent mid-word slicing!)
    sub_raw = obj.get("title_subtitle")
    title_sub = _clean_winansi(sub_raw) if isinstance(sub_raw, str) and sub_raw.strip() else None
    if title_sub:
        if len(title_sub) > 105:
            errs.append(
                f"title_subtitle exceeds 105 chars ({len(title_sub)} chars"
                "; keep crisp and complete)"
            )
        errs.extend(
            validate_stationery_text(
                title_sub, is_sea_waybill=is_sea_waybill, field_name="title_sub"
            )
        )
    upper_has_quote = any('"' in role_captions.get(r, "") for r in UPPER_QUOTE_ELIGIBLE_ROLES) or (
        title_sub is not None and '"' in title_sub
    )
    if expected_quoted_qualifiers is True and (not is_sea_waybill) and not upper_has_quote:
        errs.append(
            "want_quoted_qualifiers=true requires straight double quotes '\"' in shipper/consignee/notify or title_subtitle"
        )
    elif expected_quoted_qualifiers is False and upper_has_quote:
        errs.append(
            "want_quoted_qualifiers=false forbids '\"' in upper captions and title_subtitle"
        )

    # Column titles
    raw_cc = obj.get("cargo_column_titles") or {}
    raw_fc = obj.get("freight_column_titles") or {}
    cargo_titles: dict[str, str] = {}
    freight_titles: dict[str, str] = {}
    if isinstance(raw_cc, Mapping):
        for fn in CARGO_COLUMN_FUNCTIONS:
            v = raw_cc.get(fn)
            if isinstance(v, str) and v.strip():
                cv = _clean_winansi(v)
                if len(cv) > 78:
                    errs.append(f"cc.{fn}: exceeds 78 chars ({len(cv)} chars)")
                    continue
                errs.extend(
                    validate_stationery_text(
                        cv, is_sea_waybill=is_sea_waybill, field_name=f"cc.{fn}"
                    )
                )
                cargo_titles[fn] = cv
    if isinstance(raw_fc, Mapping):
        for fn in FREIGHT_COLUMN_FUNCTIONS:
            v = raw_fc.get(fn)
            if isinstance(v, str) and v.strip():
                cv = _clean_winansi(v)
                if len(cv) > 44:
                    errs.append(f"fc.{fn}: exceeds 44 chars ({len(cv)} chars)")
                    continue
                errs.extend(
                    validate_stationery_text(
                        cv, is_sea_waybill=is_sea_waybill, field_name=f"fc.{fn}"
                    )
                )
                freight_titles[fn] = cv
    if len(cargo_titles) != len(CARGO_COLUMN_FUNCTIONS):
        errs.append("cargo_column_titles must cover all cargo column functions")
    if len(freight_titles) != len(FREIGHT_COLUMN_FUNCTIONS):
        errs.append("freight_column_titles must cover all freight column functions")

    mid_raw = obj.get("middle_particulars_clause")
    mid_clause = _clean_winansi(mid_raw) if isinstance(mid_raw, str) and mid_raw.strip() else None
    if mid_clause:
        if len(mid_clause) > 240:
            errs.append(f"middle_particulars_clause exceeds 240 chars ({len(mid_clause)} chars)")
        errs.extend(
            validate_stationery_text(
                mid_clause, is_sea_waybill=is_sea_waybill, field_name="mid_clause"
            )
        )

    def _clean_clauses(raw_list: Any, fname: str, max_len: int) -> tuple[str, ...]:
        out_c: list[str] = []
        if isinstance(raw_list, list):
            for idx_c, item in enumerate(raw_list):
                if isinstance(item, str) and item.strip():
                    cs = _clean_winansi(item)
                    if len(cs) > max_len:
                        errs.append(f"{fname}[{idx_c}]: exceeds {max_len} chars ({len(cs)} chars)")
                        continue
                    errs.extend(
                        validate_stationery_text(
                            cs, is_sea_waybill=is_sea_waybill, field_name=f"{fname}[{idx_c}]"
                        )
                    )
                    out_c.append(cs)
        return tuple(out_c)

    cover_clauses = _clean_clauses(obj.get("cover_legal_clauses"), "cover_legal", 480)
    extra_clauses = _clean_clauses(obj.get("extra_cover_clauses"), "extra_legal", 380)
    micro_notices = _clean_clauses(obj.get("micro_legal_notices"), "micro_legal", 210)
    cargo_footer = _clean_clauses(obj.get("cargo_footer_clauses"), "cargo_footer", 300)

    if len(cover_clauses) < 2:
        errs.append("cover_legal_clauses must have >= 2 items")
    if len(micro_notices) < 2:
        errs.append("micro_legal_notices must have >= 2 items")
    if len(extra_clauses) < 4:
        errs.append("extra_cover_clauses must have >= 4 items")
    if len(cargo_footer) < 1:
        errs.append("cargo_footer_clauses must have >= 1 substantive preprinted clause")

    casing_raw = str(obj.get("caption_casing", "")).lower()
    casing = "sentence" if casing_raw == "mixed_sentence" else casing_raw
    if casing not in ("upper", "title", "sentence"):
        errs.append("invalid or missing caption_casing")
    adm = obj.get("admin_ref_style")
    if adm not in ("agent_code", "tariff_item", "shipment_ref", "office_tel", "none"):
        errs.append("invalid or missing admin_ref_style")
    if len(short_captions) != len(CORE_CAPTION_ROLES):
        errs.append("short_role_captions must cover every full caption")
    for labels in (role_captions, short_captions):
        # "Refs" is a style constraint on the newly produced bank. An
        # abbreviation alone is not evidence that a custom heading is false.
        if (directive is not None or provenance.startswith(STATIONERY_BANK_SCHEMA_VERSION)) and any(
            re.search(r"\bREFS\b", t, re.I) for t in labels.values()
        ):
            errs.append("use an intact reference caption, preserving the owner")
        if not re.search(r"\bSCAC\b", labels.get("scac_code", ""), re.I):
            errs.append("scac_code must contain SCAC")
        ref = labels.get("other_ref_box", "")
        if not re.search(r"\bREF(?:S|ERENCES?)?\b", ref, re.I) or re.search(
            r"\b(?:ORIGIN|ROUTING|CONTRACT)\b", ref, re.I
        ):
            errs.append("other_ref_box must denote a reference")
        numbers = [int(m[1]) for v in labels.values() if (m := _LEADING_BOX_NUM_RE.match(v))]
        if len(set(numbers)) != len(numbers):
            errs.append("duplicate caption box number")
    for role, short in short_captions.items():
        small = _LEADING_BOX_NUM_RE.match(short)
        full = _LEADING_BOX_NUM_RE.match(role_captions.get(role, ""))
        if small and (not full or small[1] != full[1]):
            errs.append(f"short.{role}: box number differs from full caption")
    if use_numbered and not any(_LEADING_BOX_NUM_RE.match(t) for t in role_captions.values()):
        errs.append("numbered stationery has no box numbers")
    if any_star_count != mm_star_count + short_mm_star_count:
        errs.append("multimodal asterisks only belong on route labels")
    if any_star_count and not (star_fn and star_fn.startswith("*")):
        errs.append("route asterisk requires a matching footnote")
    if star_fn and not any_star_count:
        errs.append("orphaned route footnote")

    if directive is not None:
        if casing_raw != directive["target_casing"] and not (
            casing == "sentence" and directive["target_casing"] == "mixed_sentence"
        ):
            errs.append("caption_casing conflicts with target_casing")
        if adm != directive["admin_ref_style"]:
            errs.append("admin_ref_style conflicts with directive")
        if len(cargo_footer) != directive["target_n_cargo_footer_clauses"]:
            errs.append("wrong number of cargo footer clauses")
        if bool(mid_clause) != directive["want_middle_particulars"]:
            errs.append("middle_particulars_clause presence conflicts with directive")
        if is_sea_waybill and _BILL_TYPE.search(json.dumps(obj)):
            errs.append("sea waybill contains a bill of lading reference")
    if errs:
        return None, errs[:10]

    return (
        CarrierStationeryProfile(
            profile_id=profile_id,
            carrier_tier=carrier_tier,
            caption_casing=casing,  # type: ignore[arg-type]
            use_numbered_boxes=use_numbered,
            role_captions=role_captions,
            cargo_column_titles=cargo_titles,
            freight_column_titles=freight_titles,
            middle_particulars_clause=mid_clause,
            cover_legal_clauses=cover_clauses,
            micro_legal_notices=micro_notices,
            admin_ref_style=adm,  # type: ignore[arg-type]
            provenance=provenance,
            extra_cover_clauses=extra_clauses,
            cargo_footer_clauses=cargo_footer,
            multimodal_asterisk_footnote=star_fn,
            title_subtitle=title_sub,
            short_role_captions=short_captions,
            is_sea_waybill=is_sea_waybill,
            preserve_exact_casing=True,
        ),
        [],
    )


def build_profile_task_spec(
    idx: int,
    *,
    base_seed: int,
    real_train_idioms: Mapping[str, tuple[str, ...]],
) -> dict[str, Any]:
    """Deterministically plan one stratified, real-train-calibrated Arm 2+ stationery profile task."""
    rng = derive_sub_rng(base_seed, "layer1c_arm2plus_plan", idx)
    # Independent permutations within each instrument stratum eliminate
    # index aliasing. Marginal targets are the existing per-hundred design.
    block, offset = divmod(idx, 100)
    order = list(range(100))
    derive_sub_rng(base_seed, "type_slots", block).shuffle(order)
    rank = order.index(offset)
    is_swb = rank < 18
    slot, size = (rank, 18) if is_swb else (rank - 18, 82)

    def partition(key: str) -> int:
        slots = list(range(size))
        derive_sub_rng(base_seed, "profile_directive", block, is_swb, key).shuffle(slots)
        return slots[slot]

    def assign(key: str, percent: int) -> bool:
        # Use cumulative rounding so even rare directives converge to the
        # requested conditional rate instead of rounding up in every block.
        count = round((block + 1) * size * percent / 100) - round(block * size * percent / 100)
        return partition(key) < count

    tier: CarrierTier = "unbranded"
    if partition("branding") >= (1 if is_swb else 3):
        tier = rng.choices(
            ["large_carrier", "nvocc", "regional", "boutique"],
            weights=[0.42, 0.29, 0.19, 0.10],
            k=1,
        )[0]  # type: ignore[assignment]
    doc_type = "SEA_WAYBILL" if is_swb else "BILL_OF_LADING"
    regional_style = rng.choice(_REGIONAL_STYLES)
    casing_slot = partition("case") / size
    target_casing = (
        "upper" if casing_slot < 0.50 else ("mixed_sentence" if casing_slot < 0.82 else "title")
    )
    use_numbered = assign("numbering", 9)
    want_star = assign("star", 42)
    want_quote = not is_swb and assign("quote", 41)
    want_mid_part = assign("middle", 60)
    target_n_cf = rng.choices([1, 2, 3], weights=[0.20, 0.45, 0.35], k=1)[0]
    allow_address_paren = assign("parenthetical", 16)
    allow_exporter = assign("exporter", 10)
    trailing_colon = assign("colon", 14)
    admin_style = _sample_admin_style(rng)

    title_subtitle_style = (
        rng.choices(
            [
                "Non-Negotiable Sea Waybill for Port-to-Port or Multimodal Transport",
                "For Combined Transport or Port-to-Port Shipment (Non-Negotiable)",
                "To be used for Port-to-Port or Multimodal Transport",
                "Non-Negotiable Sea Waybill - Subject to Carrier Terms",
                "null (omit subtitle)",
            ],
            weights=[0.30, 0.24, 0.20, 0.14, 0.12],
            k=1,
        )[0]
        if is_swb
        else rng.choices(
            [
                "Original - For Combined or Multimodal Transport",
                "To be used also as Port-to-Port or Multimodal Transport",
                "Original Bill of Lading for Port-to-Port or Combined Transport",
                "For Combined Transport or Port-to-Port Shipment",
                "Multimodal Transport or Port-to-Port Bill of Lading",
                "Original - Subject to Terms and Conditions on Reverse",
                "null (omit subtitle)",
            ],
            weights=[0.22, 0.22, 0.18, 0.12, 0.10, 0.08, 0.08],
            k=1,
        )[0]
    )

    if allow_exporter:
        shipper_style = rng.choices(
            [
                "shipper_slash_exporter ('Shipper / Exporter')",
                "shipper_hyphen_exporter ('Shipper - Exporter')",
                "exporter_only ('Exporter')",
            ],
            weights=[0.44, 0.32, 0.24],
            k=1,
        )[0]
    elif allow_address_paren:
        shipper_style = rng.choices(
            [
                "detailed_address_note ('Shipper (Name and Address)')",
                "detailed_address_note ('Shipper / Name and Address')",
            ],
            weights=[0.65, 0.35],
            k=1,
        )[0]
    else:
        shipper_style = rng.choices(
            [
                "plain_shipper ('Shipper' or 'SHIPPER')",
                "consignor ('Consignor' or 'Consignor and Shipper')",
                "principal_care_of ('Shipper (As principal, where \"c/o\" or similar is used)')"
                if want_quote
                else "plain_shipper ('Shipper')",
            ],
            weights=[0.83, 0.05, 0.12],
            k=1,
        )[0]

    consignee_style = (
        rng.choices(
            [
                "Consignee (Non-Negotiable)",
                "Consignee",
                "Consignee (see terms on reverse)",
                "Consignee (Name and Address)" if allow_address_paren else "Consignee",
            ],
            weights=[0.42, 0.32, 0.16, 0.10],
            k=1,
        )[0]
        if is_swb
        else (
            rng.choices(
                [
                    'Consignee (If "To Order" state Notify Party)',
                    'Consignee (Not negotiable unless consigned "To Order")',
                    'Consignee (Non-Negotiable unless consigned "To Order")',
                ],
                weights=[0.38, 0.38, 0.24],
                k=1,
            )[0]
            if want_quote
            else rng.choices(
                [
                    "Consignee",
                    "Consignee (not negotiable unless consigned to order)",
                    "Consignee or Order",
                    "Consignee (see Clause 1)",
                    "Consignee (Name and Address)" if allow_address_paren else "Consignee",
                ],
                weights=[0.42, 0.22, 0.14, 0.12, 0.10],
                k=1,
            )[0]
        )
    )

    notify_style = rng.choices(
        [
            "Notify Party",
            "Notify Party (see Clause 1)",
            "Notify Address",
            "Notify",
            "Notify Party (Carrier not responsible for failure to notify)",
            "Notify Party (Name and Address)" if allow_address_paren else "1st Notify Party",
        ],
        weights=[0.34, 0.22, 0.14, 0.12, 0.10, 0.08],
        k=1,
    )[0]

    delivery_agent_style = rng.choices(
        [
            "For delivery of goods please apply to",
            "For delivery please contact",
            "For cargo release please contact",
            "Delivery Agent",
            "Destination Agent",
        ],
        weights=[0.34, 0.28, 0.14, 0.14, 0.10],
        k=1,
    )[0]

    vessel_voyage_style = rng.choices(
        [
            "Vessel and Voyage",
            "Vessel Name & Voyage",
            "Ocean Vessel - Voyage Number",
            "Intended Vessel",
            "Vessel Name / Voyage",
            "Ocean Vessel",
            "Vessel - Voyage No",
            "Vessel & Voy No",
        ],
        weights=[0.20, 0.18, 0.14, 0.12, 0.12, 0.10, 0.08, 0.06],
        k=1,
    )[0]

    bl_number_style = (
        rng.choices(
            ["Sea Waybill No.", "Waybill No.", "Sea Waybill Number", "Document No."],
            weights=[0.38, 0.26, 0.22, 0.14],
            k=1,
        )[0]
        if is_swb
        else rng.choices(
            [
                "B/L No.",
                "Bill of Lading No.",
                "Bill of Lading Number",
                "B/L Number",
                "Document No.",
                "Transport Document Number",
            ],
            weights=[0.28, 0.24, 0.18, 0.12, 0.10, 0.08],
            k=1,
        )[0]
    )
    booking_style = rng.choices(
        [
            "Booking No.",
            "Booking Number",
            "Bkg No.",
            "B/N",
            "Carrier Booking No.",
            "Booking Ref.",
        ],
        weights=[0.38, 0.24, 0.14, 0.10, 0.10, 0.04],
        k=1,
    )[0]
    forwarding_agent_style = rng.choices(
        [
            "Forwarding Agent - References",
            "Forwarding Agent",
            "Forwarding Agent and References",
            "Forwarding Agent (see Clause 2)",
        ],
        weights=[0.36, 0.34, 0.20, 0.10],
        k=1,
    )[0]
    movement_style = rng.choices(
        [
            "Service Mode",
            "Traffic Mode",
            "Type of Move",
            "Service Type",
            "Terms of Carriage",
            "Move Type",
            "Movement",
        ],
        weights=[0.22, 0.20, 0.18, 0.16, 0.10, 0.08, 0.06],
        k=1,
    )[0]
    scac_style = rng.choices(
        ["SCAC", "Carrier Code (SCAC)", "SCAC Code"], weights=[0.66, 0.20, 0.14], k=1
    )[0]
    other_route_box_style = rng.choices(
        [
            "Point and Country of Origin",
            "Transshipment Port",
            "Onward Inland Routing",
            "Forwarding Instructions",
            "Domestic Routing and Export Instructions",
        ],
        weights=[0.34, 0.22, 0.18, 0.14, 0.12],
        k=1,
    )[0]
    marks_col_style = rng.choices(
        [
            "Container No. / Seal No. / Marks & Nos.",
            "Marks & Nos. / Container & Seal No.",
            "Marks and Numbers",
            "Marks & Nos.",
            "Container and Seal Numbers",
            "Marks & Container Nos.",
        ],
        weights=[0.22, 0.22, 0.20, 0.14, 0.12, 0.10],
        k=1,
    )[0]
    packages_col_style = rng.choices(
        [
            "No. of Packages",
            "No. of Pkgs.",
            "No. of Containers or Pkgs.",
            "Packages",
            "Number of Packages",
        ],
        weights=[0.32, 0.24, 0.18, 0.14, 0.12],
        k=1,
    )[0]
    description_col_style = rng.choices(
        [
            "Kind of Packages; Description of Goods",
            "Description of Packages and Goods",
            "Kind of Packages; Description of Goods (Said to Contain)",
            "Description of Goods (Said to Contain)",
            "Particulars Furnished by Shipper - Description of Goods",
            "Description of Goods",
        ],
        weights=[0.24, 0.20, 0.16, 0.12, 0.12, 0.16],
        k=1,
    )[0]
    meas_style = rng.choices(
        ["Measurement", "Measurement (CBM)", "Gross Measurement", "Volume"],
        weights=[0.52, 0.32, 0.14, 0.02],
        k=1,
    )[0]

    # Rotate clean generic idioms from real-train.jsonl (filtering out parenthetical address clichés!)
    inspiration: dict[str, list[str]] = {}
    pick_keys = (
        "shipper",
        "consignee_swb" if is_swb else "consignee_bl",
        "notify",
        "bl_number_swb" if is_swb else "bl_number",
        "delivery_agent",
        "export_refs",
        "num_originals",
    )
    for pk in pick_keys:
        pool = [
            x
            for x in real_train_idioms.get(pk, ())
            if not re.search(r"\b(?:vartants|dause)\b|/$|\bCONSIGNEE TO$", x, re.I)
        ]
        if pk == "export_refs":
            pool = [x for x in pool if not re.search(r"\b(?:ORIGIN|ROUTING|PORT)\b", x, re.I)]
        if pk == "notify":
            pool = [x for x in pool if not re.search(r"\bREF\b", x, re.I)]
        if is_swb:
            pool = [
                x
                for x in pool
                if not _BILL_TYPE.search(x)
                and not SWB_SURRENDER_RE.search(x)
                and not requires_document(x)
            ]
            if pk == "num_originals":
                # All historical captions in this pool were generic B/L
                # forms, including compact spelling variants FBL and Bs/L.
                # The explicit SWB directive supersedes these examples.
                continue
        if not want_quote:
            pool = [x for x in pool if '"' not in x]
        if not use_numbered:
            pool = [x for x in pool if not _LEADING_BOX_NUM_RE.match(x)]
        if not allow_address_paren:
            pool = [x for x in pool if not _ADDRESS_PAREN_RE.search(x)]
        if not allow_exporter and pk == "shipper":
            pool = [x for x in pool if "exporter" not in x.lower()]
        if pool:
            k_pick = min(3, len(pool))
            inspiration[pk] = rng.sample(pool, k=k_pick)

    guide = dict(ROLE_SEMANTIC_GUIDE)
    if is_swb:
        guide["num_originals"] = "Number of Originals or Originals Issued. No printed value."
        guide["bl_number"] = "Sea Waybill No., Waybill No. or Document No."
        guide["consignee"] = "Named consignee only"
    payload = {
        "admin_ref_style": admin_style,
        "profile_index": idx,
        "carrier_tier": tier,
        "regional_style": regional_style,
        "document_type": doc_type,
        "is_sea_waybill": is_swb,
        "target_casing": target_casing,
        "use_numbered_boxes": use_numbered,
        "want_multimodal_asterisks": want_star,
        "want_quoted_qualifiers": want_quote,
        "allow_address_parenthetical": allow_address_paren,
        "allow_exporter_in_shipper": allow_exporter,
        "trailing_colon_style": trailing_colon,
        "title_subtitle_style": title_subtitle_style,
        "shipper_label_style": shipper_style,
        "consignee_label_style": consignee_style,
        "notify_label_style": notify_style,
        "delivery_agent_style": delivery_agent_style,
        "vessel_voyage_style": vessel_voyage_style,
        "bl_number_style": bl_number_style,
        "booking_label_style": booking_style,
        "forwarding_agent_style": forwarding_agent_style,
        "movement_style": movement_style,
        "scac_style": scac_style,
        "other_route_box_style": other_route_box_style,
        "marks_col_style": marks_col_style,
        "packages_col_style": packages_col_style,
        "description_col_style": description_col_style,
        "measurement_col_style": meas_style,
        "want_middle_particulars": want_mid_part,
        "target_n_cargo_footer_clauses": target_n_cf,
        "style_inspiration_examples": inspiration,
        "roles_guide": guide,
        "cargo_column_functions": list(CARGO_COLUMN_FUNCTIONS),
        "freight_column_functions": list(FREIGHT_COLUMN_FUNCTIONS),
    }
    return {
        "profile_id": f"l1c_arm2p_{base_seed}_{idx:04d}",
        "carrier_tier": tier,
        "is_sea_waybill": is_swb,
        "expected_numbered_boxes": use_numbered,
        "expected_multimodal_asterisks": want_star,
        "expected_quoted_qualifiers": want_quote,
        "expected_allow_address_parenthetical": allow_address_paren,
        "expected_allow_exporter": allow_exporter,
        "payload": payload,
    }


async def _author_one_profile_async(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    *,
    api_key: str,
    model: str,
    reasoning_effort: str,
    spec: Mapping[str, Any],
    existing_shingles: list[frozenset[str]],
    shingle_lock: asyncio.Lock,
    max_attempts: int = 8,
    max_jaccard: float = 0.72,
) -> tuple[CarrierStationeryProfile, dict[str, Any]]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/document-parsing-r35",
        "X-Title": "DocumentParsing Layer1C Stationery Bank Builder",
    }
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _SYSTEM_PROMPT_ARM2PLUS},
        {
            "role": "user",
            "content": json.dumps(spec["payload"], ensure_ascii=True, separators=(",", ":")),
        },
    ]
    meta = {
        "api_calls": 0,
        "retries": 0,
        "dedup_rejects": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "cost_usd": 0.0,
    }
    last_err = "unknown"
    for attempt in range(1, max_attempts + 1):
        reasoning_cfg: dict[str, Any] = (
            {"enabled": False}
            if (reasoning_effort == "none" or attempt >= 2)
            else {"effort": reasoning_effort}
        )
        req_body: dict[str, Any] = {
            "model": model,
            "max_tokens": 6400 if reasoning_cfg.get("enabled") is False else 16384,
            "temperature": 0.88 if attempt == 1 else (0.72 if attempt <= 3 else 0.45),
            "reasoning": reasoning_cfg,
            "response_format": {"type": "json_object"},
            "provider": _PROVIDER,
            "usage": {"include": True},
            "messages": messages,
        }
        try:
            async with sem:
                resp = await client.post(OPENROUTER_CHAT_URL, headers=headers, json=req_body)
            meta["api_calls"] += 1
            if resp.status_code != 200:
                meta["retries"] += 1
                last_err = f"HTTP {resp.status_code}: {resp.text[:220]}"
                await asyncio.sleep(min(5.0, 0.9 * attempt))
                continue
            body = resp.json()
            usage = body.get("usage") or {}
            meta["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            meta["completion_tokens"] += int(usage.get("completion_tokens") or 0)
            cd = usage.get("completion_tokens_details") or {}
            meta["reasoning_tokens"] += int(
                cd.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0
            )
            meta["cost_usd"] += float(usage.get("cost") or 0.0)
            content = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            if not content.strip():
                meta["retries"] += 1
                last_err = "Empty model content (reasoning token budget exhausted)"
                await asyncio.sleep(min(3.0, 0.5 * attempt))
                continue
            parsed = _extract_json_dict(content)
            prof, errs = validate_and_parse_stationery_profile(
                parsed,
                profile_id=str(spec["profile_id"]),
                carrier_tier=spec["carrier_tier"],
                is_sea_waybill=bool(spec["is_sea_waybill"]),
                provenance=STATIONERY_BANK_SCHEMA_VERSION,
                directive=spec["payload"],
                expected_numbered_boxes=spec["expected_numbered_boxes"],
                expected_multimodal_asterisks=spec["expected_multimodal_asterisks"],
                expected_quoted_qualifiers=spec["expected_quoted_qualifiers"],
                expected_allow_address_parenthetical=spec["expected_allow_address_parenthetical"],
                expected_allow_exporter=spec["expected_allow_exporter"],
            )
            if prof is not None and not errs:
                sh = _prose_shingles(prof)
                async with shingle_lock:
                    max_j = 0.0
                    for prev_sh in existing_shingles:
                        j = compute_profile_prose_jaccard(sh, prev_sh)
                        if j > max_j:
                            max_j = j
                    if max_j < max_jaccard:
                        existing_shingles.append(sh)
                        return prof, meta
                meta["retries"] += 1
                meta["dedup_rejects"] += 1
                last_err = f"Prose too similar to an existing profile (Jaccard={max_j:.3f} >= {max_jaccard})"
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"{last_err}. Rewrite cargo_footer_clauses, cover_legal_clauses, and "
                            "extra_cover_clauses with distinctly different maritime legal phrasing "
                            "and sentence structures, then return ONLY the corrected JSON object."
                        ),
                    }
                )
                continue
            meta["retries"] += 1
            last_err = "; ".join(errs)
            messages.append({"role": "assistant", "content": content[:1800]})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous JSON failed validation: {last_err}. "
                        "Fix every violation strictly and return ONLY the complete corrected JSON object."
                    ),
                }
            )
        except Exception as exc:
            meta["retries"] += 1
            last_err = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, (json.JSONDecodeError, ValueError)):
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous response was invalid/truncated JSON ({last_err}). "
                            'Escape any embedded double quotes cleanly (\\") '
                            'and return ONE complete JSON object.'
                        ),
                    }
                )
            await asyncio.sleep(min(5.0, 0.9 * attempt))
    raise RuntimeError(
        f"Arm 2+ stationery authoring failed for {spec['profile_id']} after {max_attempts} attempts: {last_err}"
    )


def _revised_profile(
    profile: CarrierStationeryProfile,
    *,
    column_modes: Mapping[str, Mapping[str, str]],
    numbered_roles: Mapping[str, str],
    tier: CarrierTier,
    seed: int,
) -> CarrierStationeryProfile:
    full = dict(profile.role_captions)
    compact = dict(profile.short_role_captions or {})
    for role in CORE_CAPTION_ROLES:
        for captions in (full, compact):
            captions[role] = _LEADING_BOX_NUM_RE.sub("", captions[role])
    for captions in (full, compact):
        if not re.search(r"\bSCAC\b", captions["scac_code"], re.I):
            captions["scac_code"] = "SCAC"
        if (
            not re.search(r"\bREF", captions["other_ref_box"], re.I)
            or "ORIGIN" in captions["other_ref_box"].upper()
        ):
            label = "References"
            captions["other_ref_box"] = (
                label.upper() if captions["other_ref_box"].isupper() else label
            )
        if profile.is_sea_waybill:
            label = "Number of Originals" if captions is full else "Originals Issued"
            captions["num_originals"] = (
                label.upper() if captions["num_originals"].isupper() else label
            )
    # Use intact reference headings attested in the frozen training set.
    # "Refs." was strongly overrepresented in compact cells. Never remove
    # the owner to make a phrase fit, e.g. carrier and shipper differ.
    for role in ("other_ref_box", "export_refs", "forwarding_agent"):
        text = compact[role]
        if not re.search(r"\bREFS\b", text, re.I):
            continue
        if role == "forwarding_agent":
            label = "Forwarding Agent"
        elif "CARRIER" in text.upper():
            label = "Carrier's Ref."
        elif "EXPORT" in text.upper():
            label = "Export References"
        elif "FWD" in text.upper() or "FORWARDING" in text.upper():
            label = "Forwarding References"
        elif "SHIPPER" in text.upper():
            label = "Shipper's Ref."
        elif text.upper().rstrip(".:") == "REFS":
            label = "References"
        else:
            raise ValueError(f"{profile.profile_id}: unresolved short reference owner")
        compact[role] = label.upper() if text.isupper() else label
    for role, prefix in numbered_roles.items():
        full[role] = prefix + full[role]
        if len(prefix + compact[role]) <= 26:
            compact[role] = prefix + compact[role]

    revised = replace(
        profile,
        cargo_column_titles={**column_modes["cargo_column_titles"], **profile.cargo_column_titles},
        freight_column_titles={
            **column_modes["freight_column_titles"],
            **profile.freight_column_titles,
        },
        provenance=STATIONERY_BANK_SCHEMA_VERSION + "_offline",
        carrier_tier=tier,
        role_captions=full,
        short_role_captions=compact,
        use_numbered_boxes=bool(numbered_roles),
        admin_ref_style=_sample_admin_style(
            derive_sub_rng(seed, "admin_style", profile.profile_id)
        ),
    )
    verified, errors = validate_and_parse_stationery_profile(
        revised.to_dict(),
        profile_id=revised.profile_id,
        provenance=revised.provenance,
        carrier_tier=tier,
        is_sea_waybill=profile.is_sea_waybill,
        expected_numbered_boxes=revised.use_numbered_boxes,
        expected_multimodal_asterisks=bool(revised.multimodal_asterisk_footnote),
    )
    if verified != revised or errors:
        raise ValueError(f"{profile.profile_id}: failed revised stationery validation {errors}")
    return revised


def reprocess_arm2plus_stationery_bank(
    source: Path, out_path: Path, *, seed: int = 20261231
) -> dict[str, Any]:
    """Rebuild the reviewed 500-profile archive offline, without overwriting any receipt.

    Preserve the number of numbered and anonymous forms. Reallocate each
    independently within instrument families instead of using correlated
    document-index schedules. Reuse complete, distinct numbering patterns.
    """
    receipt = out_path.with_suffix(".manifest.json")
    ledger = out_path.with_suffix(".changes.jsonl")
    if out_path.suffix != ".jsonl" or any(
        p.exists() for p in (out_path, receipt, ledger, out_path.with_suffix(".meta.jsonl"))
    ):
        raise ValueError("Offline reprocessing requires a new .jsonl bank path")
    digest = _sha256_file(source)
    if digest != _ARCHIVE_SHA256:
        raise ValueError("Unexpected source digest for reviewed Arm 2+ archive")
    bank = load_stationery_bank(source)
    revised_profiles = revise_clause_bank(bank, seed=seed)
    if revised_profiles.keys() != {p.profile_id for p in bank}:
        raise ValueError("Clause revision changed bank membership")
    # A missing approved column is restored explicitly from its own observed
    # headings and case. A hidden render-time default cannot be audited.
    column_modes = {}
    for attr, keys in (
        ("cargo_column_titles", CARGO_COLUMN_FUNCTIONS),
        ("freight_column_titles", FREIGHT_COLUMN_FUNCTIONS),
    ):
        column_modes[attr] = {
            k: Counter(getattr(p, attr)[k] for p in bank if k in getattr(p, attr)).most_common(1)[
                0
            ][0]
            for k in keys
        }
    numbering = [
        {k: m[0] for k, v in p.role_captions.items() if (m := _LEADING_BOX_NUM_RE.match(v))}
        for p in bank
        if p.use_numbered_boxes
    ]
    patterns = [m for m in numbering if m and len(m) == len(set(m.values()))]
    if not patterns:
        raise ValueError("No valid archive numbering patterns")
    numbered: set[str] = set()
    tiers = {p.profile_id: p.carrier_tier for p in bank}
    # Assign the nearest whole proportional number of anonymous SWBs.
    # An equal number of anonymous B/Ls take the vacated branded slots.
    swb_ids = [p.profile_id for p in bank if p.is_sea_waybill]
    anon_bl = [p.profile_id for p in bank if not p.is_sea_waybill and p.carrier_tier == "unbranded"]
    branded_swb = [pid for pid in swb_ids if tiers[pid] != "unbranded"]
    anon_count = sum(t == "unbranded" for t in tiers.values())
    exchanges = round(anon_count * len(swb_ids) / len(bank)) - (len(swb_ids) - len(branded_swb))
    rng = derive_sub_rng(seed, "anonymous_slots")
    for a, b in zip(
        rng.sample(anon_bl, exchanges), rng.sample(branded_swb, exchanges), strict=True
    ):
        tiers[a], tiers[b] = tiers[b], tiers[a]
    n_swb = round(len(numbering) * len(swb_ids) / len(bank))
    for swb, n in ((True, n_swb), (False, len(numbering) - n_swb)):
        ids = [p.profile_id for p in bank if p.is_sea_waybill == swb]
        numbered.update(derive_sub_rng(seed, "numbered_slots", swb).sample(ids, n))

    records = []
    changes = []
    for old in bank:
        pid = old.profile_id
        profile = _revised_profile(
            revised_profiles[pid],
            seed=seed,
            tier=tiers[pid],
            column_modes=column_modes,
            numbered_roles=(
                derive_sub_rng(seed, "numbering", pid).choice(patterns) if pid in numbered else {}
            ),
        )
        before = old.to_dict()
        after = profile.to_dict()
        changes.append({"profile_id": pid, "changed": [k for k in before if before[k] != after[k]]})
        records.append(after)

    def jsonl(rows: list[dict[str, Any]]) -> bytes:
        return "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows).encode("ascii")

    data = jsonl(records)
    change_data = jsonl(changes)
    manifest = {
        "schema_version": STATIONERY_BANK_SCHEMA_VERSION + "_offline",
        "source_sha256": digest,
        "base_seed": seed,
        "n_profiles": len(records),
        "bank_sha256": hashlib.sha256(data).hexdigest(),
        "changes_sha256": hashlib.sha256(change_data).hexdigest(),
        "api_calls": 0,
        "total_cost_usd": 0.0,
        "changed_profiles_per_field": dict(Counter(k for row in changes for k in row["changed"])),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("xb") as fh:
        fh.write(change_data)
    with receipt.open("x", encoding="utf-8") as manifest_stream:
        json.dump(manifest, manifest_stream, indent=2)
    with out_path.open("xb") as fh:
        fh.write(data)
    return manifest


def build_arm2plus_stationery_bank(
    *,
    out_path: Path,
    n_profiles: int,
    base_seed: int,
    real_train_path: Path,
    repo_root: Path,
    model: str = DEFAULT_STATIONERY_MODEL,
    reasoning_effort: str = "none",
    concurrency: int = 24,
    max_jaccard: float = 0.72,
) -> StationeryBankBuildResult:
    """Build or resume/extend an offline Arm 2+ stationery bank JSONL + manifest.

    Resumes cleanly from any existing profiles in `out_path` (preserving cached profiles and
    cost receipts in `<out_path>.meta.jsonl`) so scaling `150 -> 500` pays only for the 350 new profiles.
    """
    if out_path.suffix != ".jsonl":
        raise ValueError("Stationery bank path must have .jsonl extension")
    if n_profiles < 1:
        raise ValueError(f"n_profiles must be >= 1, got {n_profiles}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_cache_path = out_path.with_suffix(".meta.jsonl")
    manifest_path = out_path.with_suffix(".manifest.json")

    t0 = time.perf_counter()
    idioms = mine_clean_real_train_idioms(real_train_path)
    if _content_digest(idioms) != _IDIOM_SHA256:
        raise ValueError("Inspiration inventory changed. Review before authoring")
    specs = [
        build_profile_task_spec(i, base_seed=base_seed, real_train_idioms=idioms)
        for i in range(n_profiles)
    ]

    # Reuse requires the exact source, prompt, routing and parsing contract.
    # Catch changed or truncated evidence before making the first API call.
    run_receipt = {
        "schema_version": STATIONERY_BANK_SCHEMA_VERSION,
        "real_train_sha256": _TRAIN_SHA256,
        "inspiration_sha256": _IDIOM_SHA256,
        "system_prompt_sha256": hashlib.sha256(_SYSTEM_PROMPT_ARM2PLUS.encode()).hexdigest(),
        "provider": _PROVIDER,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "max_jaccard": max_jaccard,
        "base_seed": base_seed,
    }
    request_hashes = {sp["profile_id"]: _content_digest([run_receipt, sp]) for sp in specs}
    if out_path.is_file() != manifest_path.is_file():
        raise ValueError("A published bank must have its matching build receipt")
    published: dict[str, CarrierStationeryProfile] = {}
    if manifest_path.is_file():
        prior = json.loads(manifest_path.read_bytes())
        if any(prior.get(k) != v for k, v in run_receipt.items()):
            raise ValueError("Changed bank configuration. Use a new output path")
        published = {p.profile_id: p for p in load_stationery_bank(out_path)}
    cached_rows: dict[str, dict[str, Any]] = {}
    if meta_cache_path.is_file():
        with meta_cache_path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                row = json.loads(ln)
                pid = row["profile_id"]
                if pid in cached_rows or pid not in request_hashes:
                    raise ValueError("Duplicate or unexpected profile ID in bank cache")
                if row.get("request_sha256") != request_hashes[pid]:
                    raise ValueError(f"{pid}: cached prompt provenance mismatch")
                if row.get("profile_sha256") != _content_digest(row["profile"]):
                    raise ValueError(f"{pid}: cached profile checksum mismatch")
                if pid in published and published[pid].to_dict() != row["profile"]:
                    raise ValueError(f"{pid}: cache differs from published bank")
                cached_rows[pid] = row
    if missing := published.keys() - cached_rows.keys():
        raise ValueError(f"Missing prompt receipts for {len(missing)} published profiles")

    results: list[CarrierStationeryProfile | None] = [None] * n_profiles
    existing_shingles: list[frozenset[str]] = []
    pending_indices: list[int] = []
    agg = {
        "n_cached": 0,
        "api_calls": 0,
        "retries": 0,
        "dedup_rejects": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_cost_usd": 0.0,
    }

    for i, sp in enumerate(specs):
        pid = sp["profile_id"]
        row = cached_rows.get(pid)
        if row is not None:
            prof, errs = validate_and_parse_stationery_profile(
                row["profile"],
                profile_id=pid,
                carrier_tier=sp["carrier_tier"],
                is_sea_waybill=bool(sp["is_sea_waybill"]),
                provenance=STATIONERY_BANK_SCHEMA_VERSION,
                directive=sp["payload"],
                expected_numbered_boxes=sp["expected_numbered_boxes"],
                expected_multimodal_asterisks=sp["expected_multimodal_asterisks"],
                expected_quoted_qualifiers=sp["expected_quoted_qualifiers"],
                expected_allow_address_parenthetical=sp["expected_allow_address_parenthetical"],
                expected_allow_exporter=sp["expected_allow_exporter"],
            )
            if prof is None or errs or prof.to_dict() != row["profile"]:
                raise ValueError(f"{pid}: invalid cached profile: {errs}")
            results[i] = prof
            existing_shingles.append(_prose_shingles(prof))
            agg["n_cached"] += 1
            m = row["meta"]
            for k in (
                "api_calls",
                "retries",
                "dedup_rejects",
                "prompt_tokens",
                "completion_tokens",
                "reasoning_tokens",
            ):
                agg[k] += int(m[k])
            agg["total_cost_usd"] += float(m["cost_usd"])
            continue
        pending_indices.append(i)

    print(
        f"[LAYER1C BANK] target={n_profiles} cached={agg['n_cached']} pending={len(pending_indices)} "
        f"model={model} reasoning={reasoning_effort} concurrency={concurrency}",
        flush=True,
    )

    if pending_indices:
        api_key = _load_openrouter_api_key(repo_root)

        async def _run_pending() -> None:
            sem = asyncio.Semaphore(max(1, concurrency))
            shingle_lock = asyncio.Lock()
            write_lock = asyncio.Lock()
            completed_now = 0

            async def _worker(idx_i: int) -> None:
                nonlocal completed_now
                prof, meta = await _author_one_profile_async(
                    client,
                    sem,
                    api_key=api_key,
                    model=model,
                    reasoning_effort=reasoning_effort,
                    spec=specs[idx_i],
                    existing_shingles=existing_shingles,
                    shingle_lock=shingle_lock,
                    max_jaccard=max_jaccard,
                )
                async with write_lock:
                    results[idx_i] = prof
                    completed_now += 1
                    for k in (
                        "api_calls",
                        "retries",
                        "dedup_rejects",
                        "prompt_tokens",
                        "completion_tokens",
                        "reasoning_tokens",
                    ):
                        agg[k] += int(meta.get(k) or 0)
                    agg["total_cost_usd"] += float(meta.get("cost_usd") or 0.0)
                    with meta_cache_path.open("a", encoding="utf-8") as mfh:
                        mfh.write(
                            json.dumps(
                                {
                                    "profile_id": prof.profile_id,
                                    "request_sha256": request_hashes[prof.profile_id],
                                    "profile_sha256": _content_digest(prof.to_dict()),
                                    "profile": prof.to_dict(),
                                    "meta": meta,
                                },
                                ensure_ascii=True,
                            )
                            + "\n"
                        )
                    if completed_now % 25 == 0 or completed_now == len(pending_indices):
                        dt = time.perf_counter() - t0
                        print(
                            f"  [BANK PROGRESS] {agg['n_cached'] + completed_now}/{n_profiles} "
                            f"(new={completed_now}/{len(pending_indices)}, cost=${agg['total_cost_usd']:.4f}, "
                            f"retries={agg['retries']}, elapsed={dt:.1f}s)",
                            flush=True,
                        )

            async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=20.0)) as client:
                await asyncio.gather(*(_worker(i) for i in pending_indices))

        asyncio.run(_run_pending())

    final_profiles = [p for p in results if p is not None]
    if len(final_profiles) != n_profiles:
        raise RuntimeError(
            f"Incomplete stationery bank: expected {n_profiles}, produced {len(final_profiles)}"
        )

    # Atomically write clean production JSONL ordered by profile index
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for p in final_profiles:
            fh.write(json.dumps(p.to_dict(), ensure_ascii=True) + "\n")
    tmp_path.replace(out_path)

    # Compute summary balance & SHA-256 manifest
    bank_sha = _sha256_file(out_path)
    tier_dist = Counter(p.carrier_tier for p in final_profiles)
    casing_dist = Counter(p.caption_casing for p in final_profiles)
    swb_count = sum(1 for p in final_profiles if p.is_sea_waybill)
    num_count = sum(1 for p in final_profiles if p.use_numbered_boxes)
    star_count = sum(1 for p in final_profiles if p.multimodal_asterisk_footnote is not None)
    quote_count = sum(
        1
        for p in final_profiles
        if any('"' in p.role_captions.get(r, "") for r in UPPER_QUOTE_ELIGIBLE_ROLES)
        or (p.title_subtitle is not None and '"' in p.title_subtitle)
    )

    res = StationeryBankBuildResult(
        out_path=out_path,
        manifest_path=manifest_path,
        bank_sha256=bank_sha,
        n_profiles=n_profiles,
        n_cached=int(agg["n_cached"]),
        n_generated_new=len(pending_indices),
        api_calls=int(agg["api_calls"]),
        retries=int(agg["retries"]),
        dedup_rejects=int(agg["dedup_rejects"]),
        prompt_tokens=int(agg["prompt_tokens"]),
        completion_tokens=int(agg["completion_tokens"]),
        reasoning_tokens=int(agg["reasoning_tokens"]),
        total_cost_usd=agg["total_cost_usd"],
        wall_seconds=time.perf_counter() - t0,
    )
    manifest_payload = {
        **res.to_dict(),
        **run_receipt,
        "request_inventory_sha256": _content_digest(request_hashes),
        "real_train_source": str(real_train_path),
        "balance": {
            "bill_of_lading": n_profiles - swb_count,
            "sea_waybill": swb_count,
            "carrier_tiers": dict(tier_dist),
            "caption_casings": dict(casing_dist),
            "use_numbered_boxes": num_count,
            "multimodal_asterisks": star_count,
            "quoted_qualifiers": quote_count,
        },
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    return res


__all__ = [
    "CARGO_COLUMN_FUNCTIONS",
    "CORE_CAPTION_ROLES",
    "DEFAULT_STATIONERY_MODEL",
    "FORMULAIC_BAN_RE",
    "FREIGHT_COLUMN_FUNCTIONS",
    "MULTIMODAL_ROUTE_ROLES",
    "ROLE_SEMANTIC_GUIDE",
    "STATIONERY_BANK_SCHEMA_VERSION",
    "STRICT_SCRUB_RE",
    "SWB_SURRENDER_RE",
    "StationeryBankBuildResult",
    "build_arm2plus_stationery_bank",
    "build_profile_task_spec",
    "compute_profile_prose_jaccard",
    "mine_clean_real_train_idioms",
    "reprocess_arm2plus_stationery_bank",
    "validate_and_parse_stationery_profile",
    "validate_stationery_text",
]
