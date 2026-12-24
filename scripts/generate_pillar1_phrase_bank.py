"""Generate the donor-free Pillar 1 Carrier House-Style & Content Phrase Bank (v2) via OpenRouter.

Uses `google/gemini-4-hydrogen` with high reasoning effort to create
`data/synthesis/pillar1_carrier_phrase_bank_v2.json` containing 100% original,
zero-donor, domain-authentic international ocean Bill of Lading wording across:
  1. Synthetic carriers (48 fictional liners/regional/NVOCC/forwarders + fictional SCACs/prefixes)
  2. Diverse B/L form box captions (18 slots x 16 domain-accurate phrasings each)
  3. Diverse cargo table column headers (5-col & 6-col, strictly Gross Weight in col 4/5)
  4. Carrier particulars disclaimers, witness clauses, freight charge items, negative non-handling
     cargo clauses, continuation sheet headers, and 3 structurally distinct 14-clause legal T&C sets
  5. Diverse synthetic trading companies (72 across 18 countries with authentic local addresses,
     non-placeholder phones, and unique company-matched emails), 64 synthetic vessel names, and
     72+ physically realistic ocean freight commodities strictly validated against R35 Section 17.

Fails loudly on API error, malformed JSON, real-carrier/validation leakage, R35 policy violations,
placeholder contact strings, or semantically invalid maritime captions/headers (no silent fallbacks).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from document_ocr.synthesis.direct_layout.package_policy import (  # noqa: E402
    FAMILIES,
    MATERIALS,
    QUALIFIERS,
    exact_closed_family,
    validate_phrase_bank_packages,
)

ENV_PATH = ROOT / ".env"
OUT_PATH = ROOT / "data" / "synthesis" / "pillar1_carrier_phrase_bank_v2.json"
VAL_PATH = ROOT / "data" / "curated" / "mpci-bl-r34-paddle-spatial-v1" / "validation.jsonl"
CACHE_DIR = ROOT / "data" / "synthesis" / ".phrase_bank_v2_cache"

MODEL = "google/gemini-4-hydrogen"
REASONING_EFFORT = "high"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Real major carriers / prefixes forbidden from synthetic carrier generation
FORBIDDEN_CARRIER_TOKENS = frozenset(
    {
        "MAERSK",
        "MSC",
        "MEDITERRANEAN SHIPPING",
        "CMA CGM",
        "HAPAG",
        "LLOYD",
        "COSCO",
        "EVERGREEN",
        "OOCL",
        "YANG MING",
        "ONE ",
        "OCEAN NETWORK EXPRESS",
        "ZIM ",
        "HMM",
        "WAN HAI",
        "PIL ",
        "PACIFIC INTERNATIONAL LINES",
        "KUEHNE",
        "NAGEL",
        "DHL",
        "DB SCHENKER",
        "DSV",
        "EXPEDITORS",
        "BOLLORE",
        "CEVA",
        "MAEU",
        "MSCU",
        "CMAU",
        "HLXU",
        "HLCU",
        "COSU",
        "EMCU",
        "EGLV",
        "OOLU",
        "YMLU",
        "ONEU",
        "ZIMU",
        "HDMU",
        "WHLU",
        "PCIU",
    }
)

# Forbidden non-handling terms (belong strictly to dedicated reefer fields per R35 Section 17!)
_FORBIDDEN_HANDLING_RE = re.compile(
    r"VENTILAT|HUMIDIT|CELSIUS|FAHRENHEIT|\bTEMP(?:ERATURE)?\b|SET\s*POINT|[+-]?\d+\s*°?\s*[CF]\b",
    re.IGNORECASE,
)

# Forbidden country/origin cues inside commodity `sample_marks` (origin marks are injected
# dynamically from `shipper.country` by `r35_scenario_sampler.py` so zero contradiction occurs!)
_FORBIDDEN_MARK_COUNTRY_RE = re.compile(
    r"\b(?:MADE\s+IN|ORIGIN|CHINA|JAPAN|GERMANY|INDIA|TURKEY|BRAZIL|USA|UNITED\s+STATES|"
    r"KOREA|NETHERLANDS|ITALY|FRANCE|CANADA|SPAIN|UK|UNITED\s+KINGDOM|UAE|EMIRATES|"
    r"EGYPT|SAUDI|AUSTRALIA|SINGAPORE|MALAYSIA|GHANA|VIETNAM|THAILAND|MEXICO)\b",
    re.IGNORECASE,
)

_LAZY_PHONE_RE = re.compile(r"1234|5678|8765|2345|9876|3456|7654|5555|0000|1111")


def _load_openrouter_key() -> str:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"].strip()
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("OPENROUTER_API_KEY="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError("OPENROUTER_API_KEY not found in environment or .env")


def _extract_json_object(raw: str) -> dict[str, Any]:
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"No JSON object found in LLM response: {raw[:300]!r}")
    parsed = json.loads(s[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed


def _call_openrouter(
    api_key: str, tag: str, system: str, prompt: str, *, max_tokens: int = 32000
) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{tag}.json"
    if cache_file.exists():
        print(f"  [CACHE] {tag}", flush=True)
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if not isinstance(cached, dict):
            raise ValueError(f"Expected a JSON object in {cache_file}")
        if tag.startswith("commodities_"):
            validate_phrase_bank_packages(cached)
        return cached
    payload = {
        "model": MODEL,
        "temperature": 0.75,
        "max_tokens": max_tokens,
        "reasoning": {"effort": REASONING_EFFORT},
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/document-parsing-r35",
            "X-Title": "DocumentParsing Pillar1 Phrase Bank v2",
        },
        method="POST",
    )
    last_err: Exception | None = None
    for attempt in range(3):
        t_req = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            usage = body.get("usage") or {}
            content = body["choices"][0]["message"]["content"]
            out = _extract_json_object(content)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            last_err = RuntimeError(f"HTTP {exc.code}: {err_body}")
            print(f"  [RETRY {attempt + 1}] {tag}: {last_err}", flush=True)
            time.sleep(3.0 * (attempt + 1))
        except (
            urllib.error.URLError,
            TimeoutError,
            KeyError,
            json.JSONDecodeError,
            ValueError,
        ) as exc:
            last_err = exc
            print(f"  [RETRY {attempt + 1}] {tag}: {last_err}", flush=True)
            time.sleep(3.0 * (attempt + 1))
        else:
            # A policy conflict is not a network failure. Do not retry a paid
            # call or cache a response that cannot be used for generation.
            if tag.startswith("commodities_"):
                validate_phrase_bank_packages(out)
            cache_file.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"  [OK] {tag} ({time.perf_counter() - t_req:.1f}s | "
                f"in={usage.get('prompt_tokens', '?')} out={usage.get('completion_tokens', '?')})",
                flush=True,
            )
            return out
    raise RuntimeError(f"OpenRouter call {tag} failed after 3 attempts: {last_err}") from last_err


def _prompt_carriers_and_captions() -> tuple[str, str]:
    sys_msg = (
        "You are a senior international maritime documentation director designing 100% ORIGINAL, "
        "FICTIONAL ocean Bill of Lading forms that strictly follow real UN Layout Key (UNLK) / "
        "FIATA / BIMCO maritime shipping conventions. Never copy or mention any real ocean carrier "
        "(no Maersk, MSC, CMA CGM, Hapag-Lloyd, COSCO, Evergreen, OOCL, ONE, ZIM, Yang Ming, HMM, "
        "Wan Hai, PIL, DHL, DSV, Kuehne+Nagel, Schenker). Output strict valid JSON only."
    )
    user_msg = """Generate a JSON object with keys:
1. "synthetic_carriers": array of 48 realistic fictional maritime carriers/NVOCCs/forwarders distributed evenly (12 each) across carrier_tier in ["major_liner", "regional_liner", "forwarder_hbl", "nvocc"]. Each item:
   {"name": "UPPERCASE FULL LEGAL NAME (with LTD / INC / S.A. / GMBH / PTE LTD etc.)", "scac": "4-LETTER FICTIONAL SCAC", "ctr_prefix": "3-LETTER+U (e.g. VRLU)", "bl_prefix": "3-4 LETTERS", "carrier_tier": "...", "hq_city": "UPPERCASE PORT/TRADE CITY", "hq_country": "UPPERCASE COUNTRY"}
   CRITICAL: Never reuse real carrier names or prefixes (MSCU, MAEU, CMAU, HLXU, HLCU, COSU, EMCU, OOLU, YMLU, ONEU, ZIMU, HDMU, WHLU, PCIU).
2. "box_captions": object mapping each of these 18 form slot keys to an array of 16 genuinely authentic real-world ocean B/L form box captions (ALL UPPERCASE, ASCII only — no curly apostrophes, no leading box numbers):
   keys: ["shipper", "consignee", "notify", "bl_number", "booking_export_ref", "forwarding_agent", "delivery_agent", "pre_carriage", "place_of_receipt", "vessel_voyage", "port_of_loading", "port_of_discharge", "place_of_delivery", "freight_terms", "declared_totals", "place_of_issue", "issue_sob_date", "signature_stamp"]
   STRICT DOMAIN RULES FOR CAPTIONS:
   - "shipper": authentic exporter/shipper/consignor labels ONLY (NEVER "SHIPPER (LOAD PORT)"!).
   - "consignee": authentic consignee/receiver/importer labels ONLY (NEVER "CONSIGNEE (DISCHARGE PORT)" or "RECEIVING AGENT"!).
   - "notify": authentic notify party / arrival notification labels ONLY (NEVER "CUSTOMER SERVICE"!).
   - "bl_number": authentic B/L or Sea Waybill number captions (e.g. "BILL OF LADING NO.", "B/L NO.", "DOCUMENT NO.", "MTD NUMBER" — NEVER "SERIAL NO." or "CONTROL NUMBER").
   - "freight_terms": authentic prepaid/collect/payable-at captions ONLY (NEVER mention "INCOTERMS"!).
   - "issue_sob_date": authentic date-of-issue / shipped-on-board captions ONLY (NEVER include format masks like "(MM/DD/YYYY)" or "(DD/MM/YYYY)"!).
   - "signature_stamp": ONLY Carrier / Master / Issuing Agent signature captions (e.g. "SIGNED FOR THE CARRIER", "CARRIER'S SIGNATURE & STAMP", "AUTHORIZED SIGNATURE OF CARRIER OR AGENT", "SIGNED ON BEHALF OF MASTER"). NEVER "SHIPPER'S SIGNATURE", "SIGNATURE OF CONSIGNOR", or "SIGNATURE OF CONSIGNEE"!
3. "cargo_col_headers_5col": array of 20 distinct authentic 5-element arrays [marks_hdr, pkgs_hdr, desc_hdr, gross_weight_hdr, volume_hdr] (UPPERCASE, ASCII only, no superscripts like M³ -> use M3 or CBM).
   CRITICAL: Column 4 is ALWAYS GROSS WEIGHT (e.g. "GROSS WEIGHT (KGS)", "GROSS WEIGHT", "WEIGHT (KG)", "GROSS WT."). NEVER write "NET WEIGHT" in column 4!
4. "cargo_col_headers_6col": array of 12 distinct authentic 6-element arrays [marks_hdr, ctr_seal_hdr, pkgs_hdr, desc_hdr, gross_weight_hdr, volume_hdr] (UPPERCASE, ASCII only). Column 5 is ALWAYS GROSS WEIGHT (NEVER "NET WEIGHT"!)."""
    return sys_msg, user_msg


def _prompt_clauses_and_freight() -> tuple[str, str]:
    sys_msg = (
        "You are a maritime contract attorney writing 100% ORIGINAL, legally accurate synthetic "
        "ocean Bill of Lading clauses, disclaimers, freight tariff lines, and continuation sheet "
        "headers. Never name any real shipping line. ASCII punctuation only. Output strict valid JSON only."
    )
    user_msg = """Generate a JSON object with keys:
1. "particulars_disclaimers": array of 24 distinct UPPERCASE Page-0 CARRIER particulars disclaimers (mix of crisp 110-160 char and fuller 200-300 char clauses) where the CARRIER states that weights, measures, marks, quantities, contents, and value were furnished by Shipper and are UNKNOWN TO THE CARRIER.
   CRITICAL:
   - The CARRIER is the one disclaiming knowledge (NEVER write "SHIPPER DECLARES THAT WEIGHT IS UNKNOWN"!).
   - NEVER use the exact phrase "PARTICULARS DECLARED BY" (use "PARTICULARS FURNISHED BY SHIPPER", "DETAILS SUPPLIED BY MERCHANT", "SHIPPER'S LOAD, STOW AND COUNT", etc.).
2. "witness_clauses": array of 24 distinct UPPERCASE Page-0 carrier receipt & witness clauses (160-300 chars each, e.g. "RECEIVED BY THE CARRIER IN APPARENT GOOD ORDER AND CONDITION... IN WITNESS WHEREOF THE CARRIER OR AGENT HAS SIGNED...").
3. "freight_charge_items": array of 40 distinct authentic ocean freight & liner surcharge items:
   {"description": "UPPERCASE CHARGE NAME", "basis": "CNTR|TEU|B/L|CBM|W/M|SHIPMENT"}
4. "negative_cargo_clauses": array of 30 realistic UPPERCASE non-handling commercial/regulatory cargo-body clauses (SOLAS VGM certification, free time demurrage/detention, empty container depot return, ISPM-15 wooden packing compliance, Clause 18 on-deck liberty, customs inspection costs, FIFO/CY-CY stevedoring, telex/express release, port storage, carrier lien, sanctions compliance).
   CRITICAL: MUST NOT contain ANY physical handling instruction (no Handle With Care, Keep Dry, Stack, Upright, Hooks, Temperature, Ventilation, or Humidity!).
5. "rider_titles": object with keys "container_list" (12 titles), "goods_continuation" (12 titles), "freight_schedule" (10 titles), "legal_terms" (10 titles), "end_markers" (10 strings like "*** END OF BILL OF LADING ***")."""
    return sys_msg, user_msg


def _prompt_legal_sets() -> tuple[str, str]:
    sys_msg = (
        "You are a maritime contract attorney writing 100% ORIGINAL synthetic Bill of Lading Terms "
        "and Conditions of Carriage across 3 genuinely different carrier legal architectures. "
        "Never name any real carrier. ASCII only. Output strict valid JSON only."
    )
    user_msg = """Generate a JSON object with key "legal_clause_sets": array of 3 COMPLETELY DISTINCT sets of synthetic maritime Terms and Conditions:
- Set 1: Classic European Hague-Visby Ocean Liner B/L (e.g. headings like "1. INTERPRETATION & DEFINITIONS", "2. CLAUSE PARAMOUNT", "3. CARRIER'S TARIFF", "4. HIMALAYA & SUB-CONTRACTING", "5. PORT-TO-PORT LIABILITY", "6. PACKAGE & WEIGHT LIMITATION", ...).
- Set 2: Modern Combined / Multimodal Transport B/L (COMPLETELY DIFFERENT clause titles and ordering, e.g. "ART. 1 SCOPE OF MULTIMODAL CONTRACT", "ART. 2 NEGOTIABILITY & TITLE", "ART. 3 MERCHANT'S WARRANTY & SOLAS VGM", "ART. 4 SHIPPER-PACKED UNITS", ...).
- Set 3: Regional NVOCC / House Bill of Lading Conditions (COMPLETELY DIFFERENT clause titles and ordering, e.g. "SECTION A - CONTRACTING PARTIES", "SECTION B - RECEIPT & CUSTODY", "SECTION C - FREIGHT, SURCHARGES & GENERAL LIEN", "SECTION D - FREE TIME, DEMURRAGE & DETENTION", ...).
Each set MUST have 14 objects: {"heading": "...", "body": "2 concise formal maritime legal sentences (170-260 chars)"}. Ensure heading names are genuinely distinct across all 3 sets."""
    return sys_msg, user_msg


def _prompt_companies_batch(countries: list[str], batch_label: str) -> tuple[str, str]:
    sys_msg = (
        "You are a global maritime trade data designer generating 100% FICTIONAL, hyper-realistic "
        "international exporters, importers, manufacturers, and shipping agents. Never use real "
        "multinational corporations or real carriers. Output strict valid JSON only."
    )
    user_msg = f"""Generate a JSON object with key "companies": array of {len(countries) * 4} completely fictional, culturally authentic international trading companies, industrial manufacturers, wholesalers, and maritime agencies ({batch_label}: EXACTLY 4 distinct companies per country across {json.dumps(countries)}).
Each item:
{{"name": "UPPERCASE REALISTIC LEGAL COMPANY NAME (use authentic local suffixes: CO., LTD., GMBH, B.V., S.R.L., A.S., LTDA., LLC, PTY LTD, PTE LTD, SDN BHD, S.A., S.L., K.K., etc.)", "address_line": "UPPERCASE AUTHENTIC LOCAL STREET/INDUSTRIAL ZONE, CITY, REALISTIC LOCAL POSTAL CODE (or P.O. BOX NNNNN for UAE/SA/EG where postal codes are not used!), COUNTRY", "city": "UPPERCASE REAL PORT/COMMERCIAL CITY", "country": "UPPERCASE FULL COUNTRY NAME", "country_code": "ISO2", "role_hint": "shipper|consignee|agent|any", "contact_name": "UPPERCASE CULTURALLY AUTHENTIC FULL NAME", "phone": "+CC realistic non-sequential phone digits", "email": "unique domain email matching the company name ending in .example (e.g. logistics@almanara-ind.ae.example)"}}

STRICT ANTI-PLACEHOLDER RULES:
- NEVER use "fictional-domain.example" or repeat the same email across companies! Every single company MUST have its own unique company-derived domain ending in `.example`.
- NEVER use postal code "00000"! For AE (UAE), use authentic UAE addresses like "P.O. BOX 41827, JEBEL ALI FREE ZONE, DUBAI, UNITED ARAB EMIRATES" or "PLOT 14, AL QUOZ INDUSTRIAL AREA 3, P.O. BOX 83912, DUBAI, UNITED ARAB EMIRATES".
- NEVER use sequential or dummy phone digits like "1234", "5678", "8765", "2345", "9876", "3456", "5555", "0000", "1111"! Use varied natural digits like "+971 4 881 4927", "+49 40 3741 9280", "+86 21 6389 4712"."""
    return sys_msg, user_msg


def _prompt_vessels() -> tuple[str, str]:
    sys_msg = (
        "You are a maritime shipping specialist generating 100% FICTIONAL, authentic merchant "
        "container & multipurpose vessel names. Never copy real carrier fleets (no Maersk/MSC/CMA/Evergreen/COSCO/Hapag/OOCL/ONE/ZIM/HMM/Yang Ming vessel names). ASCII only. Output strict valid JSON only."
    )
    user_msg = """Generate a JSON object with key "vessels": array of 64 completely fictional, realistic merchant container/general-cargo vessel names (ALL UPPERCASE, ASCII only, mix of "MV " prefix and bare names like "MV NORTHERN COMPASS", "CORAL MERIDIAN", "MV BALTIC TRADER", "AEGEAN HORIZON")."""
    return sys_msg, user_msg


def _prompt_commodities_batch(focus_desc: str, count: int) -> tuple[str, str]:
    sys_msg = (
        "You are a licensed customs broker & maritime cargo surveyor creating 100% physically and "
        "commercially realistic ocean freight Bill of Lading commodities mapped to a strict R35 "
        "3-axis semantic package ontology. Every commodity, HS-6 code, packaging type, weight, "
        "volume, and reefer/breakbulk classification MUST reflect real-world maritime shipping! "
        "ASCII only. Output strict valid JSON only."
    )
    user_msg = f"""Generate a JSON object with key "commodities": array of {count} diverse, physically authentic real-world ocean freight commodities ({focus_desc}).
Each item MUST have:
{{
  "description": "UPPERCASE 1-2 LINE REALISTIC MARITIME CARGO DESCRIPTION (42-95 chars, professional commercial B/L wording — no marketing fluff like 'FANCY')",
  "hs_codes": ["ACCURATE 6-DIGIT HS CODE MATCHING THE COMMODITY"],
  "package_family": one of {json.dumps(FAMILIES)},
  "package_material": null OR one of {json.dumps(MATERIALS)},
  "package_qualifiers": array (0-2 items) from {json.dumps(QUALIFIERS)},
  "type_of_packages": ONLY populated when package_family == "OTHER_PACKAGE_TYPE", otherwise null!,
  "typical_qty_range": [min_int, max_int],
  "unit_gross_kg_range": [min_float, max_float],
  "unit_cbm_range": [min_float, max_float],
  "is_reefer": boolean,
  "temp_celsius": null OR realistic setpoint number (ONLY when is_reefer=true, e.g. -20.0, -18.0, 0.5, 2.0, 4.0, 8.0, 13.5),
  "is_breakbulk": boolean,
  "handling_options": array of 0-2 STRICTLY PHYSICAL handling instructions ONLY from:
     - manipulation: "HANDLE WITH CARE", "FRAGILE - HANDLE WITH CARE", "DO NOT STACK", "NON STACKABLE", "TOP STOW ONLY", "THIS SIDE UP", "KEEP UPRIGHT", "USE NO HOOKS", "LIFT HERE ONLY"
     - dry/stowage: "KEEP DRY", "STORE IN DRY PLACE", "KEEP AWAY FROM HEAT", "PROTECT FROM MOISTURE", "STOW UNDER DECK", "CARGO LOADED ON DECK", "STOW AWAY FROM BOILERS"
     - reefer physical (ONLY if is_reefer=true): "PRE-COOLED CARGO", "KEEP FROZEN", "KEEP CHILLED"
  "sample_marks": array of 2 short authentic shipping mark lines WITHOUT any country name or origin phrase (e.g. ["PO 48291", "LOT A-774"], ["ORDER 90412", "C/NO. 1-UP"], ["REF INV-2026-88", "BATCH K42"])
}}

STRICT DOMAIN & R35 POLICY RULES (VIOLATIONS WILL BE REJECTED):
1. NEVER put ventilation, humidity, or numeric temperature settings in "handling_options" (those belong strictly to dedicated reefer fields!).
2. Use the closed family for every listed package and its plural or abbreviation.
   TRAYS -> TRAY, BINS -> BIN, SLABS -> SLAB, INGOTS -> INGOT, TUBES -> TUBE, SACKS -> SACK.
   COLLI/COLLIES -> PACKAGE, SPOOLS -> REEL, IBCs -> INTERMEDIATE_BULK_CONTAINER.
   Reserve OTHER_PACKAGE_TYPE for an uppercase noun outside every closed family,
   such as CARBOYS, KEGS, BASKETS, JARS, or DEMIJOHNS.
   Put materials and qualifiers in their own fields.
3. NEVER put country names or "MADE IN ..." / "ORIGIN ..." inside "sample_marks"!
4. PHYSICAL REALISM:
   - Compressed gas cylinders ONLY hold gases (e.g. refrigerant gas, industrial argon/nitrogen/CO2) — NEVER diesel fuel!
   - Fresh produce / meats / dairy / seafood / vaccines MUST have is_reefer=true and realistic temp_celsius; spirits/whiskey/ambient glass bottles MUST have is_reefer=false!
   - Ro-Ro / breakbulk vehicles NEVER have "full fuel tanks" (say "USED EXCAVATOR", "PASSENGER VEHICLES (DRAINED FUEL / BATTERY DISCONNECTED)", etc.).
   - Check unit_gross_kg_range * typical_qty_range is realistic for ocean containers (~4,000-26,000 kg per container) or breakbulk (~5,000-45,000 kg)!"""
    return sys_msg, user_msg


def _load_validation_party_names() -> set[str]:
    names: set[str] = set()
    if not VAL_PATH.exists():
        return names
    for line in VAL_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        pts = (rec.get("target") or {}).get("parties") or {}
        for role in ("shipper", "consignee", "forwardingAgent", "deliveryAgent"):
            p = pts.get(role)
            if isinstance(p, dict) and p.get("name"):
                names.add(re.sub(r"[^a-z0-9]", "", str(p["name"]).lower()))
    return names


def _clean_ascii(s: str) -> str:
    return (
        s.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u00b3", "3")
        .replace("\u00b0", " ")
        .strip()
    )


def _sanitize_and_validate(
    p1: dict[str, Any],
    p2: dict[str, Any],
    p2b: dict[str, Any],
    p3: dict[str, Any],
    p4: dict[str, Any],
) -> dict[str, Any]:
    validate_phrase_bank_packages(p4)
    val_names = _load_validation_party_names()
    audit_drops: dict[str, int] = {}

    def _drop(reason: str) -> None:
        audit_drops[reason] = audit_drops.get(reason, 0) + 1

    # 1. Validate & filter carriers (zero real carrier leakage!)
    carriers = []
    seen_scac: set[str] = set()
    for c in p1.get("synthetic_carriers") or []:
        name_u = _clean_ascii(str(c.get("name") or "")).upper()
        scac = re.sub(r"[^A-Z]", "", str(c.get("scac") or "").upper())[:4]
        pref = re.sub(r"[^A-Z]", "", str(c.get("ctr_prefix") or "").upper())
        if len(pref) == 3:
            pref += "U"
        elif len(pref) >= 4:
            pref = pref[:3] + "U"
        bl_pref = re.sub(r"[^A-Z]", "", str(c.get("bl_prefix") or scac).upper())[:4]
        if not name_u or len(scac) != 4 or len(pref) != 4 or scac in seen_scac:
            _drop("carrier_invalid_or_dup")
            continue
        if any(bad in f"{name_u} {scac} {pref} {bl_pref}" for bad in FORBIDDEN_CARRIER_TOKENS):
            _drop("carrier_real_leak")
            continue
        tier = str(c.get("carrier_tier") or "regional_liner")
        if tier not in ("major_liner", "regional_liner", "forwarder_hbl", "nvocc"):
            tier = "regional_liner"
        seen_scac.add(scac)
        carriers.append(
            {
                "name": name_u,
                "scac": scac,
                "ctr_prefix": pref,
                "bl_prefix": bl_pref or scac,
                "carrier_tier": tier,
                "hq_city": _clean_ascii(str(c.get("hq_city") or "ROTTERDAM")).upper(),
                "hq_country": _clean_ascii(str(c.get("hq_country") or "NETHERLANDS")).upper(),
            }
        )
    if len(carriers) < 32:
        raise RuntimeError(f"Too few valid synthetic carriers generated: {len(carriers)}")

    # 2. Validate box captions (strict semantic role checks!)
    raw_caps = p1.get("box_captions") or {}
    clean_caps: dict[str, list[str]] = {}
    cap_ban_rules: dict[str, re.Pattern[str]] = {
        "shipper": re.compile(r"LOAD\s+PORT|DISCHARGE", re.I),
        "consignee": re.compile(
            r"DISCHARGE\s+PORT|LOAD\s+PORT|RECEIVING\s+AGENT|^TO\s+ORDER|^CONSIGNED\s+TO\s+ORDER|CONSIGNEE\s+OR\s+ORDER",
            re.I,
        ),
        "notify": re.compile(r"CUSTOMER\s+SERVICE", re.I),
        "bl_number": re.compile(
            r"SERIAL\s+NO|CONTROL\s+NUMBER|SEA\s+WAYBILL|HOUSE\s+B/L|MASTER\s+B/L", re.I
        ),
        "freight_terms": re.compile(r"INCOTERM", re.I),
        "issue_sob_date": re.compile(r"MM/DD|DD/MM|YYYY", re.I),
        "signature_stamp": re.compile(r"CONSIGNEE|CONSIGNOR|SHIPPER", re.I),
    }
    for slot, items in raw_caps.items():
        ban_re = cap_ban_rules.get(slot)
        kept: list[str] = []
        seen_c: set[str] = set()
        for it in items or []:
            txt = _clean_ascii(str(it)).upper()
            if not txt or txt in seen_c:
                continue
            if ban_re and ban_re.search(txt):
                _drop(f"caption_ban:{slot}")
                continue
            seen_c.add(txt)
            kept.append(txt)
        if len(kept) < 8:
            raise RuntimeError(f"Slot {slot!r} has too few clean box captions: {len(kept)}")
        clean_caps[slot] = kept
    if len(clean_caps) < 17:
        raise RuntimeError(f"Too few box_caption slots: {len(clean_caps)}")

    # 3. Validate 5-col & 6-col cargo headers (NEVER NET WEIGHT in Gross Weight column!)
    hdrs_5: list[list[str]] = []
    for row in p1.get("cargo_col_headers_5col") or []:
        if not isinstance(row, list) or len(row) != 5:
            _drop("hdr5_shape")
            continue
        cleaned = [_clean_ascii(str(x)).upper() for x in row]
        if "NET" in cleaned[3]:
            _drop("hdr5_net_weight")
            continue
        hdrs_5.append(cleaned)
    hdrs_6: list[list[str]] = []
    for row in p1.get("cargo_col_headers_6col") or []:
        if not isinstance(row, list) or len(row) != 6:
            _drop("hdr6_shape")
            continue
        cleaned = [_clean_ascii(str(x)).upper() for x in row]
        if "NET" in cleaned[4]:
            _drop("hdr6_net_weight")
            continue
        hdrs_6.append(cleaned)
    if len(hdrs_5) < 12 or len(hdrs_6) < 8:
        raise RuntimeError(f"Too few valid cargo headers: 5col={len(hdrs_5)}, 6col={len(hdrs_6)}")

    # 4. Validate particulars disclaimers, witness clauses, freight items, negative clauses
    disclaimers: list[str] = []
    for d in p2.get("particulars_disclaimers") or []:
        txt = _clean_ascii(str(d)).upper()
        if not txt or re.search(r"PARTICULARS\s+DECLARED\s+BY", txt):
            _drop("disclaimer_ban_phrase")
            continue
        if re.search(r"SHIPPER\s+DECLARES\s+THAT\b.*UNKNOWN", txt):
            _drop("disclaimer_inverted_shipper")
            continue
        disclaimers.append(txt)
    if len(disclaimers) < 16:
        raise RuntimeError(f"Too few valid particulars disclaimers: {len(disclaimers)}")

    witness = [_clean_ascii(str(w)).upper() for w in (p2.get("witness_clauses") or []) if str(w).strip()]
    neg_clauses: list[str] = []
    _neg_ban_re = re.compile(
        r"HANDLE\s+WITH\s+CARE|KEEP\s+DRY|DO\s+NOT\s+STACK|KEEP\s+UPRIGHT|USE\s+NO\s+HOOKS|"
        r"THIS\s+SIDE\s+UP|TOP\s+STOW\s+ONLY|NON[\s-]STACKABLE|VENTILAT|HUMIDIT",
        re.I,
    )
    for nc in p2.get("negative_cargo_clauses") or []:
        txt = _clean_ascii(str(nc)).upper()
        if not txt or _neg_ban_re.search(txt):
            _drop("neg_clause_handling_leak")
            continue
        neg_clauses.append(txt)
    if len(neg_clauses) < 20 or len(witness) < 16:
        raise RuntimeError(f"Too few clauses: witness={len(witness)}, neg={len(neg_clauses)}")

    freight_items = [
        {
            "description": _clean_ascii(str(it.get("description") or "")).upper(),
            "basis": _clean_ascii(str(it.get("basis") or "CNTR")).upper(),
        }
        for it in (p2.get("freight_charge_items") or [])
        if str(it.get("description") or "").strip()
    ]
    if len(freight_items) < 28:
        raise RuntimeError(f"Too few freight charge items: {len(freight_items)}")

    # 5. Validate 3 distinct legal clause sets (headings must genuinely differ!)
    legal_sets: list[list[dict[str, str]]] = []
    for lset in p2b.get("legal_clause_sets") or []:
        if not isinstance(lset, list) or len(lset) < 12:
            continue
        cleaned_set = [
            {
                "heading": _clean_ascii(str(cl.get("heading") or "")).upper(),
                "body": _clean_ascii(str(cl.get("body") or "")),
            }
            for cl in lset
            if str(cl.get("heading") or "").strip() and str(cl.get("body") or "").strip()
        ]
        if len(cleaned_set) >= 12:
            legal_sets.append(cleaned_set)
    if len(legal_sets) < 3:
        raise RuntimeError(f"Need 3 distinct legal clause sets, got {len(legal_sets)}")
    for i in range(len(legal_sets)):
        hi = {c["heading"] for c in legal_sets[i]}
        for j in range(i + 1, len(legal_sets)):
            hj = {c["heading"] for c in legal_sets[j]}
            if len(hi & hj) >= len(hi) * 0.5:
                raise RuntimeError(
                    f"Legal clause sets {i} and {j} share too many identical headings: {hi & hj}"
                )

    # 6. Validate companies (zero validation overlap, zero lazy placeholders!)
    companies = []
    seen_emails: set[str] = set()
    seen_names: set[str] = set()
    for co in p3.get("companies") or []:
        nm = _clean_ascii(str(co.get("name") or "")).upper()
        nm_norm = re.sub(r"[^a-z0-9]", "", nm.lower())
        addr = _clean_ascii(str(co.get("address_line") or "")).upper()
        phone = _clean_ascii(str(co.get("phone") or ""))
        email = _clean_ascii(str(co.get("email") or "")).lower()
        if not nm or nm_norm in val_names or nm_norm in seen_names:
            _drop("company_dup_or_val_leak")
            continue
        if any(bad in nm for bad in FORBIDDEN_CARRIER_TOKENS):
            _drop("company_carrier_leak")
            continue
        if "fictional-domain" in email or not email or email in seen_emails:
            _drop("company_placeholder_email")
            continue
        if "00000" in addr:
            _drop("company_00000_postal")
            continue
        if _LAZY_PHONE_RE.search(re.sub(r"\D", "", phone)):
            _drop("company_lazy_phone")
            continue
        seen_names.add(nm_norm)
        seen_emails.add(email)
        companies.append(
            {
                "name": nm,
                "address_line": addr,
                "city": _clean_ascii(str(co.get("city") or "")).upper(),
                "country": _clean_ascii(str(co.get("country") or "")).upper(),
                "country_code": _clean_ascii(str(co.get("country_code") or "")).upper()[:2],
                "role_hint": str(co.get("role_hint") or "any"),
                "contact_name": _clean_ascii(str(co.get("contact_name") or "")).upper(),
                "phone": phone,
                "email": email,
            }
        )
    if len(companies) < 54:
        raise RuntimeError(
            f"Too few valid non-placeholder companies generated: {len(companies)} (drops={audit_drops})"
        )

    # 7. Validate commodities strictly against locked Section 17 R35 policy!
    commodities = []
    for item in p4["commodities"]:
        fam = item["package_family"]
        mat = item.get("package_material")
        quals = item.get("package_qualifiers", [])
        top_txt = item.get("type_of_packages")
        hs = [re.sub(r"[^0-9]", "", str(h))[:6] for h in (item.get("hs_codes") or [])]
        hs = [h for h in hs if len(h) == 6]
        desc = _clean_ascii(str(item.get("description") or "")).upper()
        if not hs or not desc:
            _drop("comm_missing_hs_or_desc")
            continue
        is_reefer = bool(item.get("is_reefer", False))
        temp_c = float(item["temp_celsius"]) if (is_reefer and item.get("temp_celsius") is not None) else None
        # Filter handling_options strictly per R35 Section 17 (NEVER ventilation/humidity/temp!)
        raw_hi = [
            _clean_ascii(str(h)).upper()
            for h in (item.get("handling_options") or [])
            if str(h).strip()
        ]
        clean_hi = []
        for h in raw_hi:
            if _FORBIDDEN_HANDLING_RE.search(h):
                _drop("comm_forbidden_handling_reefer_param")
                continue
            if (not is_reefer) and any(k in h for k in ("PRE-COOLED", "FROZEN", "CHILLED")):
                _drop("comm_reefer_handling_on_dry")
                continue
            clean_hi.append(h)
        # Filter sample_marks to strictly forbid hardcoded country/origin OR ungrounded UN numbers!
        clean_marks = []
        for mk in item.get("sample_marks") or []:
            m_u = _clean_ascii(str(mk)).upper()
            if not m_u:
                continue
            if _FORBIDDEN_MARK_COUNTRY_RE.search(m_u) or re.search(r"\bUN\s*\d{4}\b", m_u):
                _drop("comm_country_or_un_in_sample_marks")
                continue
            clean_marks.append(m_u)
        q_rng = item.get("typical_qty_range") or [10, 500]
        w_rng = item.get("unit_gross_kg_range") or [10.0, 50.0]
        v_rng = item.get("unit_cbm_range") or [0.02, 0.5]
        commodities.append(
            {
                "description": desc,
                "hs_codes": hs,
                "package_family": fam,
                "package_material": mat,
                "package_qualifiers": quals,
                "type_of_packages": top_txt,
                "typical_qty_range": [max(1, int(q_rng[0])), max(1, int(q_rng[1]))],
                "unit_gross_kg_range": [max(0.5, float(w_rng[0])), max(1.0, float(w_rng[1]))],
                "unit_cbm_range": [max(0.005, float(v_rng[0])), max(0.01, float(v_rng[1]))],
                "is_reefer": is_reefer,
                "temp_celsius": temp_c,
                "is_breakbulk": bool(item.get("is_breakbulk", False)),
                "handling_options": clean_hi,
                "sample_marks": clean_marks,
            }
        )
    if len(commodities) < 55:
        raise RuntimeError(
            f"Too few valid R35 commodities generated: {len(commodities)} (drops={audit_drops})"
        )

    vessels = []
    seen_v: set[str] = set()
    for v in p3.get("vessels") or []:
        vu = _clean_ascii(str(v)).upper()
        if not vu or vu in seen_v or any(bad in vu for bad in FORBIDDEN_CARRIER_TOKENS):
            continue
        seen_v.add(vu)
        vessels.append(vu)
    if len(vessels) < 48:
        raise RuntimeError(f"Too few valid vessels generated: {len(vessels)}")

    rider_titles = {
        k: [_clean_ascii(str(x)).upper() for x in (v or []) if str(x).strip()]
        for k, v in (p2.get("rider_titles") or {}).items()
    }

    bank = {
        "schema_version": 2,
        "generated_by_model": MODEL,
        "reasoning_effort": REASONING_EFFORT,
        "donor_free": True,
        "audit_drops": audit_drops,
        "synthetic_carriers": carriers,
        "box_captions": clean_caps,
        "cargo_col_headers_5col": hdrs_5,
        "cargo_col_headers_6col": hdrs_6,
        "particulars_disclaimers": disclaimers,
        "witness_clauses": witness,
        "freight_charge_items": freight_items,
        "negative_cargo_clauses": neg_clauses,
        "rider_titles": rider_titles,
        "legal_clause_sets": legal_sets,
        "companies": companies,
        "vessels": vessels,
        "commodities": commodities,
    }
    return bank


def _correct_package_families(source: Path, destination: Path) -> None:
    """Offline projection of exact standalone nouns. Leave the input and all other axes intact."""
    raw = source.read_bytes().decode("utf-8")
    bank = json.loads(raw)
    rows = bank["commodities"]
    changes = []
    for index, row in enumerate(rows):
        noun = row.get("type_of_packages")
        if row.get("package_family") == "OTHER_PACKAGE_TYPE" and isinstance(noun, str):
            family = exact_closed_family(noun)
            if family is not None:
                changes.append(f"commodities[{index}]: {noun} -> {family}")
                row.update(package_family=family, type_of_packages=None)
    validate_phrase_bank_packages(bank)
    newline = "\r\n" if "\r\n" in raw else "\n"
    with destination.open("x", encoding="utf-8", newline=newline) as out:
        json.dump(bank, out, indent=2, ensure_ascii=False)
        if raw.endswith("\n"):
            out.write("\n")
    for change in changes:
        print(change)
    print(f"Corrected {len(changes)} of {len(rows)} commodity packages in {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--correct-package-families",
        nargs=2,
        type=Path,
        metavar=("SOURCE", "DESTINATION"),
        help="Project exact R35 package nouns into a new bank offline, with no model requests.",
    )
    args = parser.parse_args()
    if args.correct_package_families:
        _correct_package_families(*args.correct_package_families)
        return
    api_key = _load_openrouter_key()
    t0 = time.perf_counter()
    print(
        f"Generating donor-free Pillar 1 phrase bank v2 via OpenRouter "
        f"({MODEL}, reasoning={REASONING_EFFORT}) in 8 parallel calls...",
        flush=True,
    )

    prompts = [
        ("carriers_captions", *_prompt_carriers_and_captions()),
        ("clauses_freight", *_prompt_clauses_and_freight()),
        ("legal_sets", *_prompt_legal_sets()),
        (
            "companies_a",
            *_prompt_companies_batch(
                ["CN", "DE", "AE", "IN", "TR", "BR", "US", "NL", "IT"], "Batch A"
            ),
        ),
        (
            "companies_b",
            *_prompt_companies_batch(
                ["JP", "KR", "AU", "EG", "SA", "GB", "ES", "SG", "MY"], "Batch B"
            ),
        ),
        ("vessels", *_prompt_vessels()),
        (
            "commodities_a",
            *_prompt_commodities_batch(
                "38 realistic dry/general ocean freight commodities covering PALLET, CARTON, "
                "BAG, SACK (jute/woven/paper sacks), BOX, CASE, CRATE, BUNDLE, BALE, ROLL, "
                "COIL, REEL, SKID, PIECE, UNIT",
                38,
            ),
        ),
        (
            "commodities_b",
            *_prompt_commodities_batch(
                "38 realistic specialized ocean freight commodities: 5 OTHER_PACKAGE_TYPE "
                "(CARBOYS, KEGS, BASKETS, JARS, DEMIJOHNS), 5 closed families (one each of "
                "TRAY, BIN, SLAB, INGOT, TUBE), 10 reefer perishables/pharma (realistic "
                "setpoints), 8 breakbulk heavy machinery/steel/drained Ro-Ro vehicles/dry "
                "bulk grain or ore, 10 industrial liquid/gas drums/IBCs/jerricans/compressed "
                "gas cylinders",
                38,
            ),
        ),
    ]
    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {
            name: pool.submit(_call_openrouter, api_key, name, sys_m, usr_m)
            for name, sys_m, usr_m in prompts
        }
        for name, fut in futs.items():
            results[name] = fut.result()

    merged_companies_vessels = {
        "companies": (results["companies_a"].get("companies") or [])
        + (results["companies_b"].get("companies") or []),
        "vessels": results["vessels"].get("vessels") or [],
    }
    merged_commodities = {
        "commodities": (results["commodities_a"].get("commodities") or [])
        + (results["commodities_b"].get("commodities") or []),
    }
    bank = _sanitize_and_validate(
        results["carriers_captions"],
        results["clauses_freight"],
        results["legal_sets"],
        merged_companies_vessels,
        merged_commodities,
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(bank, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[DONE in {time.perf_counter() - t0:.1f}s] Saved {OUT_PATH}\n"
        f"  audit_drops={bank['audit_drops']}\n"
        f"  carriers={len(bank['synthetic_carriers'])} | caption_slots={len(bank['box_captions'])} | "
        f"5col_hdrs={len(bank['cargo_col_headers_5col'])} | 6col_hdrs={len(bank['cargo_col_headers_6col'])}\n"
        f"  disclaimers={len(bank['particulars_disclaimers'])} | witness={len(bank['witness_clauses'])} | "
        f"freight_items={len(bank['freight_charge_items'])} | neg_clauses={len(bank['negative_cargo_clauses'])}\n"
        f"  legal_sets={len(bank['legal_clause_sets'])} | companies={len(bank['companies'])} | "
        f"vessels={len(bank['vessels'])} | commodities={len(bank['commodities'])}"
    )


if __name__ == "__main__":
    main()
