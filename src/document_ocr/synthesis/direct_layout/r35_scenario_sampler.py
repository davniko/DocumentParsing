"""Donor-free R35 shipment scenario sampler calibrated to Real-600 marginal distributions.

Combines:
  - Pinned NGA World Port Index / UNLOCODE maritime ports (`port-whitelist.jsonl`),
  - Pinned PHMSA/IMDG maritime-eligible dangerous goods (`hmt-records.jsonl`),
  - Donor-free LLM carrier phrase bank (`pillar1_carrier_phrase_bank_v1.json`),
  - Exact Section 17 R35 schema (3-axis packages, verbatim `marksAndNumbers`, country-accurate
    `partyIdentifiers[]`, `documentType`, `carrierName` + `carrierCode`, nullable
    `seals[].sealingParty`, and tightened 3-category physical `handlingInstructions`).

Every sampled `(LayoutCondition, scenario_dict)` matches empirical Real-600 field presence
rates (preventing synthetic target overcrowding) while gently upsampling rare critical regimes
(DG, reefer, OTHER_PACKAGE_TYPE, multi-seal, physical handling) for strong generalization.
"""

from __future__ import annotations

import copy
import datetime as dt
import functools
import json
import random
import re
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from document_ocr.label_schemas.bill_of_lading_r35 import order_r35_target
from document_ocr.synthesis.direct_layout.html_realizer import (
    _synth_ctr_tare_kg,
    load_carrier_phrase_bank,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import LayoutCondition
from document_ocr.synthesis.direct_layout.open_vocab_entities import (
    MAJOR_TRADING_COUNTRIES,
    TRADING_COUNTRY_NAMES,
    load_geonames_cities,
    load_public_vessel_names,
    replace_commodity_package,
    sample_carrier_corporate_footer,
    sample_carrier_footer_contact,
    sample_carrier_hq_distractor,
    sample_carrier_local_office_distractor,
    sample_open_vocab_carrier,
    sample_open_vocab_commodity,
    sample_open_vocab_company,
    synth_phone_number,
)
from document_ocr.synthesis.direct_layout.r35_loads import (
    KG_PER_POUND,
    Load,
    declare_measure,
    draw_loads,
    packed_mass_kg,
)

_VESSEL_PREFIX_RE = re.compile(r"^(?:M\.?/?V\.?|S\.?/?S\.?)\s+", re.IGNORECASE)

_REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_PORT_REGISTRY_PATH = (
    _REPO_ROOT
    / "artifacts"
    / "registries"
    / "compiled"
    / "nga-world-port-index-current-v1"
    / "port-whitelist.jsonl"
)
DEFAULT_DG_REGISTRY_PATH = (
    _REPO_ROOT
    / "artifacts"
    / "registries"
    / "compiled"
    / "dangerous-goods-phmsa-ecics-20260831-v4"
    / "hmt-records.jsonl"
)

_COUNTRY_NAMES: dict[str, str] = dict(TRADING_COUNTRY_NAMES)

_TRANSSHIPMENT_HUBS: tuple[tuple[str, str], ...] = (
    ("SINGAPORE", "SINGAPORE"),
    ("PORT KLANG", "MALAYSIA"),
    ("COLOMBO", "SRI LANKA"),
    ("SALALAH", "OMAN"),
    ("TANGIER MED", "MOROCCO"),
    ("ALGECIRAS", "SPAIN"),
    ("BUSAN", "SOUTH KOREA"),
    ("ROTTERDAM", "NETHERLANDS"),
)

_ISO6346_LETTER_VALS: dict[str, int] = {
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


def compute_iso6346_check_digit(prefix4: str, serial6: str) -> str:
    """Compute valid ISO 6346 container check digit for `prefix4 + serial6`."""
    code = (prefix4 + serial6).upper()
    total = 0
    for idx, ch in enumerate(code):
        val = int(ch) if ch.isdigit() else _ISO6346_LETTER_VALS[ch]
        total += val * (1 << idx)
    return str((total % 11) % 10)


@functools.lru_cache(maxsize=2)
def _load_ports_by_country(
    path: str | Path = DEFAULT_PORT_REGISTRY_PATH,
) -> dict[str, tuple[list[str], list[str]]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Port whitelist not found at {p}")
    by_cc: dict[str, list[str]] = defaultdict(list)
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            cc = str(row.get("country_code") or "").upper()
            name = str(row.get("port_name") or "").upper().strip()
            # Filter out parenthetical NGA alternate spellings (e.g. "AL ISKANDARIYH (ALEXANDRIA)")
            if (
                cc in _COUNTRY_NAMES
                and name
                and name.isascii()
                and len(name) <= 24
                and "(" not in name
                and ")" not in name
            ):
                by_cc[cc].append(name)
    # Curated major global maritime container hubs across ALL 52 global maritime trading economies
    curated_hubs: dict[str, list[str]] = {
        "AE": ["JEBEL ALI", "KHALIFA PORT", "PORT RASHID", "SHARJAH", "FUJAIRAH"],
        "AR": ["BUENOS AIRES", "ROSARIO", "BAHIA BLANCA"],
        "AU": ["MELBOURNE", "SYDNEY", "BRISBANE", "FREMANTLE", "ADELAIDE"],
        "BD": ["CHITTAGONG", "MONGLA"],
        "BE": ["ANTWERP", "ZEEBRUGGE", "GHENT"],
        "BH": ["KHALIFA BIN SALMAN PORT", "MINA SALMAN"],
        "BR": ["SANTOS", "PARANAGUA", "ITAJAI", "RIO DE JANEIRO", "SUAPE"],
        "CA": ["VANCOUVER", "MONTREAL", "PRINCE RUPERT", "HALIFAX"],
        "CL": ["SAN ANTONIO", "VALPARAISO", "IQUIQUE"],
        "CN": ["SHANGHAI", "NINGBO", "SHENZHEN", "QINGDAO", "XIAMEN", "TIANJIN", "GUANGZHOU"],
        "CO": ["CARTAGENA", "BUENAVENTURA", "BARRANQUILLA"],
        "DE": ["HAMBURG", "BREMERHAVEN", "WILHELMSHAVEN"],
        "DK": ["AARHUS", "COPENHAGEN", "ESBJERG"],
        "EG": ["ALEXANDRIA", "PORT SAID", "AIN SOKHNA", "DAMIETTA", "EL DEKHEILA"],
        "ES": ["VALENCIA", "BARCELONA", "ALGECIRAS", "BILBAO"],
        "FI": ["HELSINKI", "KOTKA", "RAUMA", "TURKU"],
        "FR": ["LE HAVRE", "MARSEILLE", "FOS SUR MER", "DUNKERQUE"],
        "GB": ["FELIXSTOWE", "LONDON GATEWAY", "SOUTHAMPTON", "LIVERPOOL"],
        "GR": ["PIRAEUS", "THESSALONIKI", "VOLOS"],
        "HK": ["HONG KONG"],
        "ID": ["JAKARTA", "SURABAYA", "SEMARANG", "BELAWAN"],
        "IE": ["DUBLIN", "CORK", "WATERFORD"],
        "IN": ["NHAVA SHEVA", "MUNDRA", "CHENNAI", "TUTICORIN", "HAZIRA"],
        "IT": ["GENOA", "LA SPEZIA", "TRIESTE", "NAPLES", "LIVORNO"],
        "JO": ["AQABA"],
        "JP": ["TOKYO", "YOKOHAMA", "KOBE", "NAGOYA", "OSAKA"],
        "KR": ["BUSAN", "INCHEON", "GWANGYANG"],
        "KW": ["SHUWAIKH", "SHUAIBA"],
        "LK": ["COLOMBO", "HAMBANTOTA"],
        "MA": ["CASABLANCA", "TANGIER MED", "AGADIR"],
        "MX": ["MANZANILLO", "VERACRUZ", "LAZARO CARDENAS", "ALTAMIRA"],
        "MY": ["PORT KLANG", "TANJUNG PELEPAS", "PENANG", "PASIR GUDANG"],
        "NL": ["ROTTERDAM", "AMSTERDAM", "VLISSINGEN"],
        "NO": ["OSLO", "BERGEN", "STAVANGER", "DRAMMEN"],
        "NZ": ["AUCKLAND", "TAURANGA", "LYTTELTON", "WELLINGTON"],
        "OM": ["SOHAR", "SALALAH", "MUSCAT", "DUQM"],
        "PH": ["MANILA", "CEBU", "SUBIC BAY", "DAVAO"],
        "PK": ["KARACHI", "PORT QASIM", "GWADAR"],
        "PL": ["GDANSK", "GDYNIA", "SZCZECIN"],
        "PT": ["SINES", "LISBON", "LEIXOES", "SETUBAL"],
        "QA": ["HAMAD PORT", "DOHA", "MESAIEED"],
        "RO": ["CONSTANTA"],
        "SA": ["JEDDAH", "DAMMAM", "KING ABDULLAH PORT", "JUBAIL"],
        "SE": ["GOTHENBURG", "HELSINGBORG", "MALMO", "STOCKHOLM"],
        "SG": ["SINGAPORE"],
        "SI": ["KOPER"],
        "TH": ["LAEM CHABANG", "BANGKOK", "MAP TA PHUT"],
        "TR": ["IZMIR", "MERSIN", "AMBARLI", "GEMLIK", "ALIAGA"],
        "TW": ["KAOHSIUNG", "KEELUNG", "TAICHUNG", "TAIPEI"],
        "US": [
            "LOS ANGELES",
            "LONG BEACH",
            "SAVANNAH",
            "HOUSTON",
            "NEW YORK",
            "CHARLESTON",
            "NORFOLK",
        ],
        "VN": ["HO CHI MINH CITY", "HAIPHONG", "CAI MEP", "DA NANG"],
        "ZA": ["DURBAN", "CAPE TOWN", "PORT ELIZABETH", "NGQURA"],
    }
    out: dict[str, tuple[list[str], list[str]]] = {}
    # Filter out offshore oil terminals from secondary commercial cargo ports globally
    for cc in _COUNTRY_NAMES:
        hubs = curated_hubs.get(cc, [])
        hub_set = set(hubs)
        sec = [
            nm
            for nm in dict.fromkeys(by_cc.get(cc, []))
            if nm not in hub_set and "OIL TERMINAL" not in nm and "OFFSHORE" not in nm
        ][:25]
        out[cc] = (hubs or sec[:6], sec or hubs)
    return out


# Realistic commercial UAE container & general-cargo port weights (excluding offshore oil terminals)
_UAE_COMMERCIAL_PORTS: tuple[tuple[str, float], ...] = (
    ("JEBEL ALI", 0.32),
    ("KHALIFA PORT", 0.14),
    ("PORT RASHID", 0.12),
    ("ABU DHABI", 0.08),
    ("DUBAI", 0.08),
    ("SHARJAH", 0.08),
    ("PORT KHALID", 0.05),
    ("KHOR FAKKAN", 0.05),
    ("FUJAIRAH", 0.04),
    ("MINA SAQR", 0.02),
    ("AJMAN", 0.01),
    ("UMM AL QUWAIN", 0.01),
)

# Realistic commercial Egypt container & general-cargo port weights (excluding offshore oil terminals)
_EG_COMMERCIAL_PORTS: tuple[tuple[str, float], ...] = (
    ("ALEXANDRIA", 0.28),
    ("AIN SOKHNA", 0.20),
    ("DAMIETTA", 0.16),
    ("PORT SAID", 0.14),
    ("EL DEKHEILA", 0.10),
    ("SUEZ", 0.04),
    ("ADABIYA", 0.03),
    ("SAFAGA", 0.02),
    ("ABU QIR", 0.02),
    ("PORT TAWFIQ", 0.01),
)

# Realistic maritime port/terminal/sub-port qualifiers (generalizable commercial terminals & US/CA states)
_PORT_QUALIFIERS: dict[str, tuple[str, ...]] = {
    "JEBEL ALI": ("JEBEL ALI (TERMINAL 1)", "JEBEL ALI (TERMINAL 2)", "JEBEL ALI (DUBAI)"),
    "PORT KLANG": ("PORT KLANG, NORTH PORT", "PORT KLANG, WESTPORT"),
    "NHAVA SHEVA": ("NHAVA SHEVA (JNPT)", "NHAVA SHEVA - NSICT"),
    "ALEXANDRIA": ("ALEXANDRIA (EL DEKHEILA)", "ALEXANDRIA OLD PORT"),
    "PORT SAID": ("PORT SAID EAST", "PORT SAID WEST"),
    "DAMIETTA": ("DAMIETTA - DCHC", "DAMIETTA (DUMYAT)"),
    "AMBARLI": ("AMBARLI (MARPORT) PORT", "AMBARLI (KUMPORT)"),
    "ROTTERDAM": ("ROTTERDAM - MAASVLAKTE", "ROTTERDAM (EUROPOORT)"),
    "ANTWERP": ("ANTWERP - QUAY 1742", "ANTWERP (DEURGANCKDOK)"),
    "SHANGHAI": ("SHANGHAI - YANGSHAN", "SHANGHAI (WAIGAOQIAO)"),
    "NINGBO": ("NINGBO - BEILUN", "NINGBO (MEISHAN)"),
    "SHENZHEN": ("SHENZHEN (YANTIAN)", "SHENZHEN (SHEKOU)"),
    "QINGDAO": ("QINGDAO - QIANWAN",),
    "BUSAN": ("BUSAN NEW PORT", "BUSAN (NORTH PORT)"),
    "SINGAPORE": ("SINGAPORE (PASIR PANJANG)", "SINGAPORE - TUAS"),
    "HAMBURG": ("HAMBURG - ALTENWERDER", "HAMBURG (BURCHARDKAI)"),
    "LOS ANGELES": ("LOS ANGELES, CA", "LOS ANGELES (CA)"),
    "LONG BEACH": ("LONG BEACH, CA",),
    "SAVANNAH": ("SAVANNAH, GA", "SAVANNAH (GA)"),
    "HOUSTON": ("HOUSTON, TX", "HOUSTON (TX)"),
    "NEW YORK": ("NEW YORK, NY", "NEW YORK (NEWARK)"),
    "CHARLESTON": ("CHARLESTON, SC", "CHARLESTON (SC)"),
    "NORFOLK": ("NORFOLK, VA",),
    "VANCOUVER": ("VANCOUVER, BC",),
    "MONTREAL": ("MONTREAL, QC",),
    "DAMMAM": ("DAMMAM - KING ABDULAZIZ PORT",),
    "JEDDAH": ("JEDDAH ISLAMIC PORT",),
    "FELIXSTOWE": ("FELIXSTOWE (TRINITY TML)",),
}

_ORIGIN_SURFACE_ALIASES: dict[str, tuple[str, ...]] = {
    "US": ("USA", "U.S.A.", "UNITED STATES"),
    "GB": ("UK", "U.K.", "UNITED KINGDOM"),
    "KR": ("KOREA", "SOUTH KOREA", "KOREAN"),
    "IN": ("INDIA", "INDIAN"),
    "CN": ("CHINA", "P.R. CHINA", "CHINESE"),
    "DE": ("GERMANY", "GERMAN"),
    "IT": ("ITALY", "ITALIAN"),
    "FR": ("FRANCE", "FRENCH"),
    "TR": ("TURKEY", "TURKISH"),
    "AE": ("UAE", "U.A.E.", "UNITED ARAB EMIRATES"),
    "SA": ("KSA", "SAUDI ARABIA"),
    "JP": ("JAPAN", "JAPANESE"),
    "ES": ("SPAIN", "SPANISH"),
    "NL": ("NETHERLANDS", "DUTCH"),
}

_PORT_UNLOCODE_MAP: dict[str, str] = {
    "SHANGHAI": "CNSHA",
    "NINGBO": "CNNGB",
    "SHENZHEN": "CNSZX",
    "QINGDAO": "CNTAO",
    "XIAMEN": "CNXMN",
    "TIANJIN": "CNTXG",
    "GUANGZHOU": "CNCAN",
    "NHAVA SHEVA": "INNSA",
    "MUNDRA": "INMUN",
    "CHENNAI": "INMAA",
    "HAMBURG": "DEHAM",
    "BREMERHAVEN": "DEBRV",
    "ROTTERDAM": "NLRTM",
    "ANTWERP": "BEANR",
    "FELIXSTOWE": "GBFXT",
    "LE HAVRE": "FRLEH",
    "GENOA": "ITGOA",
    "LA SPEZIA": "ITSPE",
    "VALENCIA": "ESVLC",
    "BARCELONA": "ESBCN",
    "IZMIR": "TRIZM",
    "MERSIN": "TRMER",
    "AMBARLI": "TRAMB",
    "BUSAN": "KRPUS",
    "TOKYO": "JPTYO",
    "YOKOHAMA": "JPYOK",
    "SINGAPORE": "SGSIN",
    "PORT KLANG": "MYPKG",
    "JEBEL ALI": "AEJEA",
    "KHALIFA PORT": "AEKHL",
    "ALEXANDRIA": "EGALY",
    "PORT SAID": "EGPSD",
    "HOUSTON": "USHOU",
    "SAVANNAH": "USSAV",
    "NEW YORK": "USNYC",
    "LOS ANGELES": "USLAX",
    "SANTOS": "BRSSZ",
    "DURBAN": "ZADUR",
    "LAEM CHABANG": "THLCH",
    "HO CHI MINH CITY": "VNSGN",
    "JAKARTA": "IDJKT",
}


def _enrich_port_qualifier(port_name: str, cc: str, rng: random.Random) -> str:
    """Occasionally enrich a bare port name with an authentic terminal/sub-port/state qualifier (~12%)."""
    base = port_name.upper().strip()
    quals = _PORT_QUALIFIERS.get(base)
    if quals and rng.random() < (0.28 if cc in ("US", "CA") else 0.14):
        return rng.choice(quals)
    if rng.random() < 0.04 and "PORT" not in base and len(base) <= 16:
        return f"{base} ({rng.choice(['CT1', 'CT2', 'NORTH TML', 'CONTAINER TML'])})"
    return port_name


def _synth_goods_origin(
    orig_cc: str,
    orig_city: str,
    pol_name: str,
    rng: random.Random,
) -> tuple[dict[str, str], str]:
    """Synthesize diverse REAL-149 goods.origin objects (`name`, `identifier`, alias, City+Country).

    Returns `(origin_dict, origin_kind)` where `origin_kind` is one of
    `'standard_country' | 'alias_or_adj' | 'city_country' | 'locode_pair' | 'locode_only'`.
    """
    cty_upper = _COUNTRY_NAMES[orig_cc].upper()
    roll = rng.random()
    if roll < 0.62:
        nm = cty_upper.title() if rng.random() < 0.22 else cty_upper
        return {"name": nm}, "standard_country"
    if roll < 0.76 and orig_cc in _ORIGIN_SURFACE_ALIASES:
        nm = rng.choice(_ORIGIN_SURFACE_ALIASES[orig_cc])
        return {"name": nm}, "alias_or_adj"
    if roll < 0.85:
        city_clean = re.sub(r"\s*\(.*?\)", "", orig_city).strip()
        if city_clean and city_clean.upper() != cty_upper:
            nm = (
                f"{city_clean.title()}, {cty_upper.title()}"
                if rng.random() < 0.55
                else f"{city_clean.upper()}, {cty_upper}"
            )
            return {"name": nm}, "city_country"
        return {"name": cty_upper}, "standard_country"
    # UN/LOCODE identifier (~15%, half paired with country name, half identifier-only!)
    pol_base = re.sub(r"\s*[\(\-,].*$", "", pol_name).upper().strip()
    locode = _PORT_UNLOCODE_MAP.get(pol_base)
    if not locode:
        c3 = re.sub(r"[^A-Z]", "", orig_city.upper())[:3].ljust(3, "X")
        locode = f"{orig_cc.upper()}{c3}"
    if rng.random() < 0.55:
        return {"name": cty_upper, "identifier": locode}, "locode_pair"
    return {"identifier": locode}, "locode_only"


def _pick_port(
    ports_by_cc: Mapping[str, tuple[list[str], list[str]]],
    cc: str,
    fallback_city: str,
    rng: random.Random,
) -> str:
    if cc == "AE":
        return rng.choices(
            [p for p, _ in _UAE_COMMERCIAL_PORTS],
            weights=[w for _, w in _UAE_COMMERCIAL_PORTS],
            k=1,
        )[0]
    if cc == "EG":
        return rng.choices(
            [p for p, _ in _EG_COMMERCIAL_PORTS],
            weights=[w for _, w in _EG_COMMERCIAL_PORTS],
            k=1,
        )[0]
    pair = ports_by_cc.get(cc)
    if not pair:
        return fallback_city
    hubs, sec = pair
    if hubs and (not sec or rng.random() < 0.78):
        return rng.choice(hubs)
    return rng.choice(sec or hubs or [fallback_city])


def compute_imo_check_digit(stem6: str) -> str:
    """Compute exact 7th IMO vessel number check digit: sum(d_i * (7 - i)) mod 10."""
    if len(stem6) != 6 or not stem6.isdigit():
        raise ValueError(f"Expected 6-digit IMO stem, got {stem6!r}")
    total = sum(int(ch) * (7 - idx) for idx, ch in enumerate(stem6))
    return str(total % 10)


def _synth_voyage_number(rng: random.Random) -> str:
    """Generate authentic maritime voyage numbers spanning 3/4/5/6/7/8/9-char real B/L styles."""
    style = rng.choices(
        ["short3_dir", "short_dir", "alnum9", "alpha2_num", "long_dir", "alpha3_num", "numeric"],
        weights=[0.07, 0.28, 0.18, 0.14, 0.12, 0.12, 0.09],
        k=1,
    )[0]
    dirs = "EWNSAB"
    alnum = "0123456789ABCDEFGHJKLMNPQRSTWXYZ"
    letters = "ABCDEFGHJKLMNPQRSTWXYZ"
    if style == "short3_dir":
        return f"{rng.randint(10, 99):02d}{rng.choice(dirs)}"
    if style == "short_dir":
        return f"{rng.randint(1, 999):03d}{rng.choice(dirs)}"
    if style == "alnum9":
        tail2 = rng.choice(["MA", "TK", "EA", "WA", "NA", "SA", "EU", "AS"])
        mid = "".join(rng.choice(alnum) for _ in range(5))
        return f"0{mid}{rng.randint(1, 9)}{tail2}"
    if style == "alpha2_num":
        p2 = "".join(rng.choice(letters) for _ in range(2))
        return f"{p2}{rng.randint(100, 999)}{rng.choice(dirs)}"
    if style == "alpha3_num":
        p3 = "".join(rng.choice(letters) for _ in range(3))
        if rng.random() < 0.50:
            return f"{p3}{rng.randint(1000, 9999)}"
        return f"{p3}{rng.randint(1000, 9999)}{rng.choice(dirs)}"
    if style == "long_dir":
        if rng.random() < 0.25:
            return f"{rng.randint(24000, 26999)}{rng.choice(['WW', 'EE', 'NN', 'SS'])}"
        return f"{rng.randint(2300, 26999)}{rng.choice(dirs)}"
    return f"{rng.randint(100, 99999):05d}"


def _extend_hs_code(code6: str, rng: random.Random) -> str:
    """Extend a 6-digit HS stem to realistic 6/8/10/12-digit tariff codes matching Real-600."""
    stem = "".join(ch for ch in str(code6) if ch.isdigit())[:6].ljust(6, "0")
    target_len = rng.choices([6, 8, 10, 12], weights=[0.26, 0.36, 0.26, 0.12], k=1)[0]
    if target_len == 6:
        return stem
    suffix_pairs = ("00", "10", "20", "30", "40", "90", "99", "01", "19", "80")
    extra_pairs = (target_len - 6) // 2
    return stem + "".join(rng.choice(suffix_pairs) for _ in range(extra_pairs))


@functools.lru_cache(maxsize=2)
def _load_maritime_dg(path: str | Path = DEFAULT_DG_REGISTRY_PATH) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"PHMSA DG registry not found at {p}")
    military_cw_re = re.compile(
        r"\b(?:WHITE\s+PHOSPHORUS|AMMUNITION|WARHEADS?|TORPEDO(?:ES)?|GRENADES?|BOMBS?|ROCKETS?|"
        r"MISSILES?|TEAR[\s-]+(?:GAS|PRODUCING)|PHOSGENE|CHLOROPICRIN|MUSTARD|LEWISITE|SARIN|SOMAN|"
        r"TABUN|RICIN|SAXITOXIN|ANTHRAX|CHLOROARSINE|INFECTIOUS\s+SUBSTANCE|BIOLOGICAL\s+SUBSTANCE|"
        r"TOXINS,\s+EXTRACTED|BURSTERS?|BURSTING\s+CHARGE|PROJECTILES?|LANDMINES?|"
        r"DETONATORS?|BLASTING|PROPELLANTS?|GUNPOWDER|BLACK\s+POWDER|TRINITROTOLUENE|TETRYL|"
        r"CARTRIDGES\s+FOR\s+WEAPONS|FISSILE|URANIUM|PLUTONIUM|HEXANITRODIPHENYLAMINE)\b",
        re.IGNORECASE,
    )
    out: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("maritime_eligible") or not row.get("un_number"):
                continue
            if not row.get("hazard_category") or row.get("nos_entry"):
                continue
            psn = str(row.get("proper_shipping_name") or "").upper().strip()
            if not psn or len(psn) > 65 or not psn.isascii() or military_cw_re.search(psn):
                continue
            out.append(
                {
                    "unNumber": str(row["un_number"]),
                    "hazardCategory": str(row["hazard_category"]),
                    "subsidiaryHazardCategories": list(
                        row.get("subsidiary_hazard_categories") or []
                    ),
                    "packingGroupCategory": row.get("packing_group_category"),
                    "properShippingName": psn,
                }
            )
    if not out:
        raise RuntimeError(f"No maritime-eligible DG records loaded from {p}")
    return out


def _synth_party_identifiers_base(
    country_code: str, rng: random.Random, *, role_key: str = "shipper"
) -> list[dict[str, str]]:
    """Generate base country-appropriate typed R35 `partyIdentifiers[]` covering all 10 enum values."""
    cc = country_code.upper()

    def digits(n: int) -> str:
        return "".join(str(rng.randint(0, 9)) for _ in range(n))

    def alnum(n: int) -> str:
        chars = "0123456789ABCDEFGHJKLMNPQRSTWXYZ"
        return "".join(rng.choice(chars) for _ in range(n))

    # ~3.5% global OTHER_PARTY_IDENTIFIER (DUNS / LEI) so all 10 R35 enum classes have robust support
    if rng.random() < 0.035:
        if rng.random() < 0.55:
            return [
                {
                    "identifierType": "OTHER_PARTY_IDENTIFIER",
                    "value": f"{digits(2)}-{digits(3)}-{digits(4)}",
                }
            ]
        return [
            {
                "identifierType": "OTHER_PARTY_IDENTIFIER",
                "value": f"{digits(4)}00{alnum(12)}{digits(2)}",
            }
        ]

    if cc == "AE":
        # UAE FTA policy-aligned distribution: TRN (100...3) maps primarily to TAX_REGISTRATION_NUMBER,
        # with VAT NO. -> VALUE_ADDED_TAX_NUMBER and TAX ID -> TAX_IDENTIFICATION_NUMBER caption-locked.
        ae_roll = rng.random()
        trn15 = "100" + digits(11) + "3"
        if role_key == "consignee":
            if ae_roll < 0.48:
                ids = [{"identifierType": "TAX_REGISTRATION_NUMBER", "value": trn15}]
                ae_2nd = rng.random()
                if ae_2nd < 0.14:
                    ids.append(
                        {
                            "identifierType": "COMMERCIAL_REGISTRATION_NUMBER",
                            "value": f"CN-{digits(7)}",
                        }
                    )
                elif ae_2nd < 0.24:
                    ids.append(
                        {
                            "identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER",
                            "value": f"AE{digits(8)}",
                        }
                    )
                return ids
            if ae_roll < 0.66:
                ids = [{"identifierType": "VALUE_ADDED_TAX_NUMBER", "value": trn15}]
                if rng.random() < 0.15:
                    ids.append(
                        {
                            "identifierType": "COMMERCIAL_REGISTRATION_NUMBER",
                            "value": f"CN-{digits(7)}",
                        }
                    )
                return ids
            if ae_roll < 0.80:
                ids = [{"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": trn15}]
                if rng.random() < 0.16:
                    ids.append(
                        {
                            "identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER",
                            "value": f"AE{digits(8)}",
                        }
                    )
                return ids
            if ae_roll < 0.88:
                return [
                    {"identifierType": "COMMERCIAL_REGISTRATION_NUMBER", "value": f"CN-{digits(7)}"}
                ]
            if ae_roll < 0.95:
                return [
                    {
                        "identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER",
                        "value": f"AE{digits(8)}",
                    }
                ]
            if ae_roll < 0.975:
                yr = rng.randint(1968, 2002)
                return [
                    {
                        "identifierType": "NATIONAL_IDENTITY_NUMBER",
                        "value": f"784-{yr}-{digits(7)}-{rng.randint(1, 9)}",
                    }
                ]
            return [
                {
                    "identifierType": "PASSPORT_NUMBER",
                    "value": f"{rng.choice('ABCDEFGHKMNPRSTW')}{digits(8)}",
                }
            ]
        if ae_roll < 0.42:
            ids = [{"identifierType": "TAX_REGISTRATION_NUMBER", "value": trn15}]
            if role_key == "shipper" and rng.random() < 0.20:
                ids.append(
                    {"identifierType": "COMMERCIAL_REGISTRATION_NUMBER", "value": f"CN-{digits(7)}"}
                )
            return ids
        if ae_roll < 0.58:
            return [{"identifierType": "VALUE_ADDED_TAX_NUMBER", "value": trn15}]
        if ae_roll < 0.72:
            return [{"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": trn15}]
        if ae_roll < 0.85:
            return [
                {
                    "identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER",
                    "value": f"AE{digits(8)}",
                }
            ]
        if ae_roll < 0.96:
            return [
                {"identifierType": "COMMERCIAL_REGISTRATION_NUMBER", "value": f"CN-{digits(7)}"}
            ]
        if ae_roll < 0.985:
            yr = rng.randint(1968, 2002)
            return [
                {
                    "identifierType": "NATIONAL_IDENTITY_NUMBER",
                    "value": f"784-{yr}-{digits(7)}-{rng.randint(1, 9)}",
                }
            ]
        return [
            {
                "identifierType": "PASSPORT_NUMBER",
                "value": f"{rng.choice('ABCDEFGHKMNPRSTW')}{digits(8)}",
            }
        ]

    # ~0.6% non-UAE personal/private consignee/shipper national ID or passport
    priv_roll = rng.random()
    if priv_roll < 0.003:
        return [
            {
                "identifierType": "NATIONAL_IDENTITY_NUMBER",
                "value": f"{digits(3)}-{digits(4)}-{digits(7)}-{digits(1)}",
            }
        ]
    if priv_roll < 0.006:
        return [{"identifierType": "PASSPORT_NUMBER", "value": f"{cc}{digits(7)}"}]

    # China USCC checked BEFORE generic IMPORTER_EXPORTER_REGISTRATION_NUMBER so authentic CN shippers
    # emit their 18-char USCC (plus ~28% CargoX/NAFEZA `CN-02-<USCC>` / `CN-<7d>` Exporter Reg ID!).
    if cc == "CN":
        chars = "0123456789ABCDEFGHJKLMNPQRTUWXY"
        usci = "91" + digits(6) + "".join(rng.choice(chars) for _ in range(10))
        if role_key == "shipper" and rng.random() < 0.28:
            ier_cn = rng.choice([f"CN-02-{usci}", f"CN-{digits(7)}", digits(10)])
            if rng.random() < 0.55:
                return [
                    {"identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER", "value": ier_cn}
                ]
            return [
                {"identifierType": "UNIFIED_SOCIAL_CREDIT_CODE", "value": usci},
                {"identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER", "value": ier_cn},
            ]
        return [{"identifierType": "UNIFIED_SOCIAL_CREDIT_CODE", "value": usci}]

    # Global advance-manifest Importer/Exporter Registration Number calibrated to REAL-149
    # Policy alignment: India GSTIN belongs STRICTLY to TAX_REGISTRATION_NUMBER, never IER!
    # Also include authentic CargoX/NAFEZA UUID/GUID exporter IDs (~2.5%) & short 5-6 digit IDs (~3.0%)!
    imp_exp_p = 0.34 if role_key == "shipper" else (0.05 if role_key == "consignee" else 0.0)
    if imp_exp_p > 0.0 and rng.random() < imp_exp_p:
        let = rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ")
        rare_roll = rng.random()
        if role_key == "shipper" and rare_roll < 0.075:
            hex_c = "0123456789abcdef"
            u_raw = (
                f"{''.join(rng.choice(hex_c) for _ in range(8))}-"
                f"{''.join(rng.choice(hex_c) for _ in range(4))}-"
                f"4{''.join(rng.choice(hex_c) for _ in range(3))}-"
                f"{rng.choice('89ab')}{''.join(rng.choice(hex_c) for _ in range(3))}-"
                f"{''.join(rng.choice(hex_c) for _ in range(12))}"
            )
            u_val = u_raw.upper() if rng.random() < 0.50 else u_raw
            return [{"identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER", "value": u_val}]
        if rare_roll < 0.165:
            short_val = digits(rng.choice([5, 6]))
            short_type = (
                "COMMERCIAL_REGISTRATION_NUMBER"
                if rng.random() < 0.35
                else "IMPORTER_EXPORTER_REGISTRATION_NUMBER"
            )
            return [{"identifierType": short_type, "value": short_val}]
        ier_cands = [
            digits(rng.choice([8, 9, 10, 12])),
            f"{cc}-01-{digits(10)}",
            f"{cc}-{digits(7)}",
            f"{cc}{let}{digits(8)}",
            f"{cc}{digits(8)}",
            f"0{digits(11)}",
        ]
        if cc == "IN":
            pan_i = (
                "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(5)) + digits(4) + let
            )
            ier_cands.extend([pan_i, digits(10)])
        return [
            {
                "identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER",
                "value": rng.choice(ier_cands),
            }
        ]
    if cc == "BR":
        cnpj = f"{digits(2)}.{digits(3)}.{digits(3)}/0001-{digits(2)}"
        return [{"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": cnpj}]
    if cc == "AU":
        return [{"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": digits(11)}]
    if cc == "TR":
        tr_roll = rng.random()
        if tr_roll < 0.35:
            ids = [
                {
                    "identifierType": "VALUE_ADDED_TAX_NUMBER",
                    "value": ("TR" + digits(10)) if rng.random() < 0.50 else digits(10),
                }
            ]
            if role_key in ("shipper", "consignee") and rng.random() < 0.18:
                ids.append(
                    {"identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER", "value": digits(10)}
                )
            return ids
        if tr_roll < 0.70:
            ids = [
                {
                    "identifierType": "TAX_IDENTIFICATION_NUMBER",
                    "value": digits(10) if rng.random() < 0.65 else ("TR" + digits(10)),
                }
            ]
            if role_key in ("shipper", "consignee") and rng.random() < 0.16:
                ids.append({"identifierType": "COMMERCIAL_REGISTRATION_NUMBER", "value": digits(8)})
            return ids
        if tr_roll < 0.85:
            return [
                {
                    "identifierType": "COMMERCIAL_REGISTRATION_NUMBER",
                    "value": digits(16) if rng.random() < 0.50 else digits(8),
                }
            ]
        return [{"identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER", "value": digits(10)}]
    if cc == "IN":
        # Strict §17.3 policy: India GSTIN -> TAX_REGISTRATION_NUMBER, PAN -> TAX_IDENTIFICATION_NUMBER,
        # IEC -> IMPORTER_EXPORTER_REGISTRATION_NUMBER (including authentic PAN+IEC+GSTIN triples!).
        in_roll = rng.random()
        pan = (
            "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(5))
            + digits(4)
            + rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ")
        )
        gst = f"{digits(2)}{pan}1Z{rng.randint(1, 9)}"
        if in_roll < 0.34:
            return [{"identifierType": "TAX_REGISTRATION_NUMBER", "value": gst}]
        if in_roll < 0.62 and role_key == "shipper":
            return [
                {"identifierType": "TAX_REGISTRATION_NUMBER", "value": gst},
                {
                    "identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER",
                    "value": pan if rng.random() < 0.55 else digits(10),
                },
            ]
        if in_roll < 0.76 and role_key in ("shipper", "notify", "consignee"):
            return [
                {"identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER", "value": pan},
                {"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": pan},
                {"identifierType": "TAX_REGISTRATION_NUMBER", "value": gst},
            ]
        if in_roll < 0.90:
            return [
                {"identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER", "value": digits(10)}
            ]
        return [{"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": pan}]
    if cc in (
        "DE",
        "NL",
        "IT",
        "ES",
        "GB",
        "BE",
        "FR",
        "PL",
        "GR",
        "SE",
        "DK",
        "PT",
        "RO",
        "SI",
        "IE",
        "FI",
    ):
        vat = f"{cc}{digits(9)}" + ("B01" if cc == "NL" else "")
        ids = [{"identifierType": "VALUE_ADDED_TAX_NUMBER", "value": vat}]
        eu_extra = rng.random()
        if eu_extra < 0.08:
            ids.append(
                {
                    "identifierType": "ECONOMIC_OPERATOR_REGISTRATION_NUMBER",
                    "value": f"{cc}{digits(9)}",
                }
            )
        elif eu_extra < 0.28:
            ids.append(
                {
                    "identifierType": "COMMERCIAL_REGISTRATION_NUMBER",
                    "value": digits(rng.choice([5, 8])),
                }
            )
        return ids
    if cc == "EG":
        # Egyptian consignees/importers carry 9-digit TAX ID (70%), TAX ID + VAT pair (12%),
        # VAT (10%), IMPORTER ID solo/paired (5%), or CRN (3%) — ~82% carry 9-digit TIN matching ACID[:9]!
        eg_roll = rng.random()
        tax9 = digits(9)
        if eg_roll < 0.70:
            return [{"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": tax9}]
        if eg_roll < 0.82 and role_key in ("shipper", "consignee"):
            return [
                {
                    "identifierType": "TAX_IDENTIFICATION_NUMBER",
                    "value": f"{tax9[:3]}-{tax9[3:6]}-{tax9[6:]}",
                },
                {"identifierType": "VALUE_ADDED_TAX_NUMBER", "value": tax9},
            ]
        if eg_roll < 0.92:
            return [{"identifierType": "VALUE_ADDED_TAX_NUMBER", "value": tax9}]
        if eg_roll < 0.97 and role_key in ("shipper", "consignee"):
            if rng.random() < 0.55:
                return [
                    {"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": tax9},
                    {"identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER", "value": digits(9)},
                ]
            return [{"identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER", "value": tax9}]
        return [{"identifierType": "COMMERCIAL_REGISTRATION_NUMBER", "value": digits(8)}]
    if cc in ("SA", "OM", "QA", "KW", "BH", "JO"):
        if role_key == "consignee":
            if rng.random() < 0.72:
                ids = [
                    {
                        "identifierType": "TAX_IDENTIFICATION_NUMBER",
                        "value": digits(10) if cc != "SA" else ("3" + digits(13) + "3"),
                    }
                ]
                if rng.random() < 0.16:
                    ids.append(
                        {"identifierType": "COMMERCIAL_REGISTRATION_NUMBER", "value": digits(10)}
                    )
                return ids
            return [{"identifierType": "VALUE_ADDED_TAX_NUMBER", "value": digits(15)}]
        if rng.random() < 0.45:
            return [{"identifierType": "COMMERCIAL_REGISTRATION_NUMBER", "value": digits(10)}]
        return [
            {
                "identifierType": "TAX_IDENTIFICATION_NUMBER",
                "value": f"{cc}-{digits(8)}" if cc != "SA" else ("3" + digits(13) + "3"),
            }
        ]
    if cc == "US":
        return [
            {"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": f"{digits(2)}-{digits(7)}"}
        ]
    if cc in ("KR", "JP", "TW", "MY", "VN", "TH", "ID", "SG", "PH", "CL", "MX", "HK"):
        # Strict country coherence: UNIFIED_SOCIAL_CREDIT_CODE belongs strictly to CN, NEVER SG/TW/MY/HK!
        r_al = rng.random()
        if r_al < 0.50:
            tin_al = (
                f"{digits(3)}-{digits(2)}-{digits(5)}"
                if cc == "KR"
                else (f"{cc}{digits(8)}" if rng.random() < 0.40 else digits(10))
            )
            return [{"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": tin_al}]
        if r_al < 0.78:
            return [{"identifierType": "VALUE_ADDED_TAX_NUMBER", "value": f"{cc}-{digits(9)}"}]
        return [{"identifierType": "COMMERCIAL_REGISTRATION_NUMBER", "value": f"{cc}-{digits(8)}"}]
    if rng.random() < 0.62:
        return [
            {
                "identifierType": "TAX_IDENTIFICATION_NUMBER",
                "value": f"{cc}-{digits(8)}" if rng.random() < 0.50 else digits(10),
            }
        ]
    return [{"identifierType": "COMMERCIAL_REGISTRATION_NUMBER", "value": f"{cc}-{digits(8)}"}]


def _synth_party_identifiers(
    country_code: str, rng: random.Random, *, role_key: str = "shipper"
) -> list[dict[str, str]]:
    """Generate authentic 1-to-3 typed R35 `partyIdentifiers[]` calibrated to real cardinality & country rules.

    Guarantees:
    - Country-authentic TIN/VAT formats (bare 9-digit TINs restricted strictly to EG, never leaking onto
      non-EG shippers where they collide with Egyptian importer TINs).
    - Calibrated ~12-15% overall multi-ID role share (<=2.5% triples), including authentic derived
      shipper IER+TIN/VAT/USCC pairs without blind same-value duplication.
    - Deterministic reading-order preservation (never shuffles `ids` out of printed OCR order).
    """
    ids = _synth_party_identifiers_base(country_code, rng, role_key=role_key)
    cc = country_code.upper()
    m_rng = random.Random(rng.getrandbits(32))
    eu_ccs = (
        "DE",
        "NL",
        "IT",
        "ES",
        "GB",
        "BE",
        "FR",
        "PL",
        "GR",
        "SE",
        "DK",
        "PT",
        "RO",
        "SI",
        "IE",
        "FI",
    )

    def _d(n: int) -> str:
        return "".join(str(m_rng.randint(0, 9)) for _ in range(n))

    def _make_extra(kind: str, base_val: str) -> dict[str, str]:
        base_digits = re.sub(r"\D+", "", base_val)
        if kind == "IMPORTER_EXPORTER_REGISTRATION_NUMBER":
            if role_key == "shipper" and len(base_digits) >= 7 and m_rng.random() < 0.45:
                stem = base_digits[:10]
                return {
                    "identifierType": kind,
                    "value": m_rng.choice([f"{cc}-{stem}", f"{cc}-01-{stem}"]),
                }
            return {
                "identifierType": kind,
                "value": m_rng.choice([f"{cc}-{_d(7)}", f"{cc}-01-{_d(9)}", _d(10)]),
            }
        if kind == "TAX_IDENTIFICATION_NUMBER":
            if cc == "EG":
                v = (
                    f"{base_digits[:3]}-{base_digits[3:6]}-{base_digits[6:9]}"
                    if (len(base_digits) == 9 and m_rng.random() < 0.45)
                    else _d(9)
                )
            elif cc == "AE":
                v = "100" + _d(11) + "3"
            elif cc == "US":
                v = f"{_d(2)}-{_d(7)}"
            elif cc == "KR":
                v = f"{_d(3)}-{_d(2)}-{_d(5)}"
            elif cc == "SA":
                v = "3" + _d(13) + "3"
            else:
                v = f"{cc}-{_d(8)}" if m_rng.random() < 0.55 else _d(10)
            return {"identifierType": kind, "value": v}
        if kind == "VALUE_ADDED_TAX_NUMBER":
            if cc in eu_ccs:
                return {"identifierType": kind, "value": f"{cc}{_d(9)}"}
            if cc == "AE":
                return {"identifierType": kind, "value": "100" + _d(11) + "3"}
            if cc == "EG":
                v = (
                    f"{base_digits[:3]}-{base_digits[3:6]}-{base_digits[6:9]}"
                    if (len(base_digits) == 9 and m_rng.random() < 0.35 and base_val == base_digits)
                    else _d(9)
                )
                return {"identifierType": kind, "value": v}
            return {
                "identifierType": kind,
                "value": f"{cc}{_d(9)}" if m_rng.random() < 0.55 else f"{cc}-{_d(9)}",
            }
        if kind == "COMMERCIAL_REGISTRATION_NUMBER":
            return {"identifierType": kind, "value": f"CN-{_d(7)}" if cc == "AE" else _d(8)}
        if kind == "ECONOMIC_OPERATOR_REGISTRATION_NUMBER":
            return {"identifierType": kind, "value": f"{cc}{_d(9)}"}
        if kind == "TAX_REGISTRATION_NUMBER":
            return {
                "identifierType": kind,
                "value": "100" + _d(11) + "3" if cc == "AE" else f"TRN-{_d(9)}",
            }
        return {"identifierType": "OTHER_PARTY_IDENTIFIER", "value": f"{_d(2)}-{_d(3)}-{_d(4)}"}

    seen_pairs = {(x["identifierType"], x["value"]) for x in ids}
    seen_vals = {x["value"] for x in ids}
    first_val = str(ids[0]["value"]) if ids else ""
    first_type = str(ids[0]["identifierType"]) if ids else ""

    # Calibrated on top of base multi-ID rate (~10%) to land total multi-ID roles at ~13-16% (vs 13.0% real)
    p_add_2nd = (
        0.065
        if role_key == "shipper"
        else (0.025 if role_key in ("consignee", "notify") else 0.015)
    )
    if len(ids) == 1 and m_rng.random() < p_add_2nd:
        if m_rng.random() < 0.14 and first_type in (
            "IMPORTER_EXPORTER_REGISTRATION_NUMBER",
            "TAX_IDENTIFICATION_NUMBER",
            "VALUE_ADDED_TAX_NUMBER",
        ):
            extra = _make_extra(first_type, "")
        else:
            cand_types = [
                "IMPORTER_EXPORTER_REGISTRATION_NUMBER",
                "TAX_IDENTIFICATION_NUMBER",
                "VALUE_ADDED_TAX_NUMBER",
                "COMMERCIAL_REGISTRATION_NUMBER",
            ]
            if cc in eu_ccs:
                cand_types.append("ECONOMIC_OPERATOR_REGISTRATION_NUMBER")
            elif cc == "AE":
                cand_types.append("TAX_REGISTRATION_NUMBER")
            cand_types = [t for t in cand_types if t != first_type]
            if (
                role_key == "shipper"
                and "IMPORTER_EXPORTER_REGISTRATION_NUMBER" in cand_types
                and m_rng.random() < 0.45
            ):
                chosen_t = "IMPORTER_EXPORTER_REGISTRATION_NUMBER"
            else:
                chosen_t = m_rng.choice(cand_types)
            extra = _make_extra(chosen_t, first_val)
        key = (extra["identifierType"], extra["value"])
        if key not in seen_pairs and extra["value"] not in seen_vals:
            ids.append(extra)
            seen_pairs.add(key)
            seen_vals.add(extra["value"])

    # Keep 3-ID triples rare (~1.5-2.5%, matching real 1.7% instead of inflated 6.3%)
    p_add_3rd = (
        0.015 if role_key == "shipper" else (0.008 if role_key in ("consignee", "notify") else 0.0)
    )
    if len(ids) == 2 and m_rng.random() < min(0.25, p_add_3rd / max(0.05, p_add_2nd)):
        present_types = {x["identifierType"] for x in ids}
        triple_pool = [
            "COMMERCIAL_REGISTRATION_NUMBER",
            "IMPORTER_EXPORTER_REGISTRATION_NUMBER",
            "TAX_IDENTIFICATION_NUMBER",
            "VALUE_ADDED_TAX_NUMBER",
        ]
        if cc in eu_ccs:
            triple_pool.append("ECONOMIC_OPERATOR_REGISTRATION_NUMBER")
        elif cc == "AE":
            triple_pool.append("TAX_REGISTRATION_NUMBER")
        avail = [t for t in triple_pool if t not in present_types]
        if avail:
            extra3 = _make_extra(m_rng.choice(avail), first_val)
            key3 = (extra3["identifierType"], extra3["value"])
            if key3 not in seen_pairs and extra3["value"] not in seen_vals:
                ids.append(extra3)
                seen_pairs.add(key3)
                seen_vals.add(extra3["value"])

    # Vary which type appears first on ~35% of multi-ID roles BEFORE placement so both target and
    # rendered OCR share the exact same reading order (zero out-of-OCR-order inversions).
    if len(ids) >= 2 and m_rng.random() < 0.35:
        ids = [ids[1], ids[0], *ids[2:]]
    return ids


_LEASING_CTR_PREFIXES: tuple[str, ...] = (
    "TLLU",
    "TCKU",
    "CAXU",
    "GESU",
    "BEAU",
    "FFAU",
    "TEMU",
    "SEGU",
    "BMOU",
    "UETU",
    "TRHU",
    "TRLU",
    "FSCU",
    "CRXU",
    "DRYU",
    "FCIU",
    "GAOU",
    "SLVU",
    "HPCU",
    "TARU",
    "SZLU",
    "CLHU",
    "GCXU",
    "TGBU",
    "DFSU",
    "TGHU",
    "CXDU",
    "CXRU",
    "MSDU",
    "APHU",
    "ACSU",
    "MONU",
    "PHCU",
    "VMCU",
    "NSSU",
    "CTSU",
    "SGMU",
    "PELU",
    "BCSU",
    "TMCU",
)


def _avoid_digit_adjacent_oi(prefix: str) -> str:
    """Prevent Nimbus Mono O/0 and I/1 OCR aliasing right at an alpha-to-digit boundary."""
    if not prefix:
        return prefix
    last = prefix[-1].upper()
    if last == "O":
        return prefix[:-1] + "X"
    if last == "I":
        return prefix[:-1] + "K"
    return prefix


def _synth_bl_number(carrier: Mapping[str, Any], pol_name: str, rng: random.Random) -> str:
    """Synthesize diverse Bill of Lading numbers calibrated to REAL-749 empirical formats:
    pure 8-10d numeric, short <=5-char, long alpha+port+digits (incl. trailing check letter & /YY),
    SCAC+7-9d, digit-prefixed alphanumeric, and 3-/4-segment slash/hyphen delimited."""
    style = rng.choices(
        ["numeric", "long_alpha", "scac_digits", "digit_pref", "delimited", "short_id"],
        weights=[0.24, 0.34, 0.17, 0.11, 0.10, 0.04],
        k=1,
    )[0]
    no_oi = str.maketrans({"O": "X", "I": "K"})
    bl_pref = (
        re.sub(r"[^A-Z0-9]", "", str(carrier.get("bl_prefix") or "MRDN").upper())[:4] or "MRDN"
    ).translate(no_oi)
    scac = (
        re.sub(r"[^A-Z]", "", str(carrier.get("scac") or bl_pref).upper())[:4] or "MRDN"
    ).translate(no_oi)
    scac_safe = _avoid_digit_adjacent_oi(scac)
    pol_code = (re.sub(r"[^A-Z]", "", pol_name.upper())[:3].ljust(3, "X")).translate(no_oi)
    letters = "ABCDEFGHJKLMNPQRSTWXYZ"
    alnum = "0123456789ABCDEFGHJKLMNPQRSTWXYZ"

    def d(n: int) -> str:
        return "".join(str(rng.randint(1 if i == 0 else 0, 9)) for i in range(n))

    if style == "short_id":
        # Authentic short 4-5 char real B/L IDs (~4% in REAL-749, e.g. 84721, A9412)
        if rng.random() < 0.65:
            return d(rng.choice([4, 5]))
        return f"{rng.choice(letters)}{d(rng.choice([3, 4]))}"
    if style == "numeric":
        return d(rng.choices([8, 9, 10], weights=[0.25, 0.50, 0.25], k=1)[0])
    if style == "long_alpha":
        sub = rng.choices(
            ["scac_city_num", "scac_2l_num", "city_alnum", "trailing_chk", "trailing_yy"],
            weights=[0.32, 0.24, 0.20, 0.12, 0.12],
            k=1,
        )[0]
        if sub == "scac_city_num":
            return f"{scac}{pol_code}{d(rng.randint(7, 9))}"
        if sub == "scac_2l_num":
            p2 = "".join(rng.choice(letters) for _ in range(2))
            return f"{scac}{p2}{d(rng.randint(6, 9))}"
        if sub == "trailing_chk":
            return f"{_avoid_digit_adjacent_oi(scac_safe[:3])}{d(7)}{rng.choice(letters)}"
        if sub == "trailing_yy":
            return f"{scac[:3]}{pol_code}{d(rng.randint(5, 7))}/{rng.choice(['24', '25', '26'])}"
        return f"{bl_pref}{''.join(rng.choice(alnum) for _ in range(rng.randint(8, 11)))}"
    if style == "scac_digits":
        return f"{scac_safe}{d(rng.randint(7, 9))}"
    if style == "digit_pref":
        if rng.random() < 0.55:
            p2 = "".join(rng.choice(letters) for _ in range(rng.choice([2, 3])))
            return f"{rng.randint(1, 9)}{p2}{d(rng.randint(6, 8))}"
        return f"{d(3)}{scac[:3]}{pol_code[:3]}{d(rng.randint(3, 5))}"
    # delimited: 3-segment AND 4-segment real slash formats (`TML/69341/ALX/0423`)
    if rng.random() < 0.42:
        return (
            f"{scac[:3]}/{d(5)}/{pol_code}/{rng.randint(1, 12):02d}{rng.choice(['24', '25', '26'])}"
        )
    sep1 = rng.choice(["/", "-"])
    sep2 = "-" if sep1 == "/" else "/"
    return f"{scac[:3]}{sep1}{pol_code}{sep2}{d(rng.randint(4, 6))}"


def _synth_seal_number(rng: random.Random) -> str:
    """Generate authentic diverse seal numbers (5-9d numeric, 1-letter+7d, 2-4 letter prefix, hyphenated)."""
    style = rng.choices(
        ["numeric", "short_num", "alpha1", "alpha2", "alpha34", "hyphen"],
        weights=[0.24, 0.08, 0.14, 0.18, 0.16, 0.20],
        k=1,
    )[0]
    letters = "ABCDEFGHJKLMNPQRSTWXYZ"
    if style == "numeric":
        n_dig = rng.randint(6, 9)
        return "".join(str(rng.randint(0, 9)) for _ in range(n_dig))
    if style == "short_num":
        return "".join(str(rng.randint(1 if i == 0 else 0, 9)) for i in range(5))
    if style == "alpha1":
        return f"{rng.choice(letters)}{rng.randint(1000000, 9999999)}"
    if style == "alpha2":
        p = "".join(rng.choice(letters) for _ in range(2))
        return f"{p}{rng.randint(100000, 9999999)}"
    if style == "alpha34":
        p = "".join(rng.choice(letters) for _ in range(rng.choice([3, 4])))
        return f"{p}{rng.randint(10000, 999999)}"
    p1 = "".join(rng.choice(letters) for _ in range(2))
    # Match Real-Train-600's 18.4% AA-BB1234567 hyphenated carrier seals (e.g. ML-KR0638417)!
    if rng.random() < 0.90:
        p2 = "".join(rng.choice(letters) for _ in range(2))
        return f"{p1}-{p2}{rng.randint(1000000, 9999999)}"
    return f"{p1}-{rng.randint(100000, 9999999)}"


def _build_containers(
    *,
    n_ctrs: int,
    ctr_prefix: str,
    is_reefer: bool,
    temp_c: float | None,
    rng: random.Random,
    temp_unit: str = "celsius",
    cargo_state: str = "solid_packaged",
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, int]]:
    if n_ctrs <= 0:
        return [], {}, {}
    type_desc: str | None = None
    if is_reefer:
        size_cat: str | None = rng.choices(
            ["FORTY_FOOT_HIGH_CUBE", "FORTY_FOOT_STANDARD_HEIGHT", "TWENTY_FOOT_STANDARD_HEIGHT"],
            weights=[0.74, 0.18, 0.08],
            k=1,
        )[0]
        # Strictly REFRIGERATED whenever reefer commodity is sampled (kills semantic_frozen_in_dry!)
        type_cat: str | None = "REFRIGERATED"
    else:
        # Calibrated strictly to REAL-749 AND physically compatible with `cargo_state`
        # (never places solid machinery/turbines inside a PRESSURIZED_TANK!).
        eq_choices: list[tuple[str | None, str | None]] = [
            ("FORTY_FOOT_HIGH_CUBE", "GENERAL_PURPOSE"),
            ("TWENTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE"),
            ("FORTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE"),
            ("FORTY_FIVE_FOOT_HIGH_CUBE", "GENERAL_PURPOSE"),
            ("TWENTY_FOOT_HIGH_CUBE", "GENERAL_PURPOSE"),
            (None, None),
            ("FORTY_FOOT_STANDARD_HEIGHT", "OPEN_TOP"),
            ("FORTY_FOOT_HIGH_CUBE", "INSULATED"),
            ("TWENTY_FOOT_STANDARD_HEIGHT", "PRESSURIZED_TANK"),
            ("FORTY_FOOT_STANDARD_HEIGHT", "PLATFORM"),
            ("FORTY_FOOT_STANDARD_HEIGHT", "PLATFORM_COLLAPSIBLE"),
            ("TWENTY_FOOT_STANDARD_HEIGHT", "DRY_BULK"),
            ("TWENTY_FOOT_STANDARD_HEIGHT", "VENTILATED_GENERAL_PURPOSE"),
        ]
        eq_weights: list[float] = [
            0.573,
            0.253,
            0.045,
            0.045,
            0.012,
            0.031,
            0.012 if cargo_state in ("heavy_machinery", "solid_packaged") else 0.0,
            0.007,
            0.045 if cargo_state == "liquid_bulk" else 0.0,
            0.005 if cargo_state in ("heavy_machinery", "solid_packaged") else 0.0,
            0.002 if cargo_state in ("heavy_machinery", "solid_packaged") else 0.0,
            0.025 if cargo_state == "dry_bulk" else 0.0,
            0.005 if cargo_state in ("dry_bulk", "solid_packaged") else 0.0,
        ]
        size_cat, type_cat = rng.choices(eq_choices, weights=eq_weights, k=1)[0]
        # Real Val-149: 21/21 (100%) containers with omitted size/type carry typeDescription=None
        # (NEVER invented phrases like "MODIFIED BOX UNIT" / "HEAVY DUTY CONTAINER"!).
        type_desc = None

    # Authentic unsealed equipment (~35% open/flat/bulk + ~6.5% enclosed GP -> ~8.5% overall matching REAL-149!)
    unsealed_rng = random.Random(rng.getrandbits(32))
    if is_reefer or type_cat == "PRESSURIZED_TANK":
        doc_unsealed = False
    elif type_cat in ("PLATFORM", "PLATFORM_COLLAPSIBLE", "OPEN_TOP", "DRY_BULK"):
        doc_unsealed = unsealed_rng.random() < 0.35
    else:
        doc_unsealed = unsealed_rng.random() < 0.065

    # Calibrated reefer temperatureSetpoint: NEVER on INSULATED (schema rule!), and leave ~22% of
    # REFRIGERATED containers with unstated temperature (kills `-15.0°C` hallucination on dry/reefer docs!)
    emit_reefer_temp = bool(
        is_reefer
        and type_cat == "REFRIGERATED"
        and temp_c is not None
        and unsealed_rng.random() < 0.78
    )

    # Calibrated sealingParty policy matching REAL-149 (SHIPPER 50%, TERMINAL_OR_AGENT 22%,
    # CARRIER 20%, CUSTOMS 8%; 0% synthetic VETERINARY/INSPECTION_AGENCY!), including mixed dual-seals.
    dual_seal = (not doc_unsealed) and (rng.random() < 0.14)
    has_explicit_sp = (not doc_unsealed) and (rng.random() < (0.28 if dual_seal else 0.125))
    mixed_dual_sp = bool(dual_seal and has_explicit_sp and rng.random() < 0.35)
    primary_sp = (
        rng.choices(
            ["SHIPPER", "TERMINAL_OR_AGENT", "CARRIER", "CUSTOMS"],
            weights=[0.50, 0.22, 0.20, 0.08],
            k=1,
        )[0]
        if has_explicit_sp
        else None
    )
    has_numeric_vgm = rng.random() < 0.018
    tare_by_id: dict[str, int] = {}
    vgm_dp: dict[str, int] = {}
    # 72% mixed leasing/owner prefixes across multi-container shipments; ALWAYS independent random serials!
    mix_prefixes = n_ctrs >= 2 and rng.random() < 0.72
    # Match Real-Train-600: ~28% of multi-container docs use near-consecutive seal batches (diff 1-4)!
    consec_seals = n_ctrs >= 2 and rng.random() < 0.28
    seal_batch_prefix = ""
    seal_batch_cur = 0
    seal_batch_width = 7
    if consec_seals:
        letters = "ABCDEFGHJKLMNPQRSTWXYZ"
        s_kind = rng.choices(
            ["alpha2", "alpha1", "numeric", "hyphen"], weights=[0.38, 0.22, 0.24, 0.16], k=1
        )[0]
        if s_kind == "alpha2":
            seal_batch_prefix = "".join(rng.choice(letters) for _ in range(2))
            seal_batch_width = 7
        elif s_kind == "alpha1":
            seal_batch_prefix = rng.choice(letters)
            seal_batch_width = 7
        elif s_kind == "hyphen":
            p1_h = "".join(rng.choice(letters) for _ in range(2))
            if rng.random() < 0.85:
                p2_h = "".join(rng.choice(letters) for _ in range(2))
                seal_batch_prefix = f"{p1_h}-{p2_h}"
                seal_batch_width = 7
            else:
                seal_batch_prefix = f"{p1_h}-"
                seal_batch_width = 6
        else:
            seal_batch_prefix = ""
            seal_batch_width = rng.choice([7, 8])
        lo = 10 ** (seal_batch_width - 1)
        hi = 10**seal_batch_width - 200
        seal_batch_cur = rng.randint(lo, hi)

    # Authentic mixed container size/type on ~14% of non-reefer multi-container shipments
    # (eliminates 0% mixed-size structural zero; e.g. 20'GP + 40'HC GP or 40'GP + 40'OT).
    mix_sz_rng = random.Random(rng.getrandbits(32))
    secondary_sz_tp: tuple[str | None, str | None] | None = None
    secondary_start_idx = n_ctrs
    if (not is_reefer) and n_ctrs >= 2 and size_cat is not None and mix_sz_rng.random() < 0.14:
        alt_cands = [
            p
            for p in (
                ("TWENTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE"),
                ("FORTY_FOOT_HIGH_CUBE", "GENERAL_PURPOSE"),
                ("FORTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE"),
                ("FORTY_FOOT_STANDARD_HEIGHT", "OPEN_TOP"),
            )
            if p != (size_cat, type_cat)
        ]
        if alt_cands:
            secondary_sz_tp = mix_sz_rng.choice(alt_cands)
            secondary_start_idx = mix_sz_rng.randint(1, n_ctrs - 1)

    used_eq: set[str] = set()

    out: list[dict[str, Any]] = []
    for idx in range(n_ctrs):
        eff_size_cat, eff_type_cat = (
            secondary_sz_tp
            if (secondary_sz_tp is not None and idx >= secondary_start_idx)
            else (size_cat, type_cat)
        )
        pref = (
            rng.choice(_LEASING_CTR_PREFIXES)
            if (mix_prefixes or rng.random() < 0.55)
            else ctr_prefix
        )
        while True:
            # Allow full 000000..999999 serial range (~10% leading-zero serials, matching real ISO 6346!)
            ser6 = f"{rng.randint(0, 999999):06d}"
            chk = compute_iso6346_check_digit(pref, ser6)
            eq_id = f"{pref}{ser6}{chk}"
            if eq_id not in used_eq:
                used_eq.add(eq_id)
                break
        entry: dict[str, Any] = {
            "equipmentIdentifier": eq_id,
        }
        if not doc_unsealed:
            if consec_seals:
                if idx > 0:
                    seal_batch_cur += rng.randint(1, 4)
                s_num_primary = f"{seal_batch_prefix}{seal_batch_cur:0{seal_batch_width}d}"
            else:
                s_num_primary = _synth_seal_number(rng)
            seal1: dict[str, Any] = {"sealNumber": s_num_primary}
            if primary_sp is not None:
                seal1["sealingParty"] = primary_sp
            seals: list[dict[str, Any]] = [seal1]
            if dual_seal:
                s_num2 = _synth_seal_number(rng)
                while s_num2 == s_num_primary:
                    s_num2 = _synth_seal_number(rng)
                seal2: dict[str, Any] = {"sealNumber": s_num2}
                if has_explicit_sp and (not mixed_dual_sp):
                    sp2_pool = [
                        x
                        for x in ("CUSTOMS", "SHIPPER", "TERMINAL_OR_AGENT", "CARRIER")
                        if x != primary_sp
                    ]
                    seal2["sealingParty"] = rng.choice(sp2_pool)
                seals.append(seal2)
                if rng.random() < 0.022:
                    s_num3 = _synth_seal_number(rng)
                    while s_num3 in (s_num_primary, s_num2):
                        s_num3 = _synth_seal_number(rng)
                    seal3: dict[str, Any] = {"sealNumber": s_num3}
                    if has_explicit_sp:
                        sp3_pool = [
                            x
                            for x in ("CUSTOMS", "CARRIER", "TERMINAL_OR_AGENT", "SHIPPER")
                            if x != primary_sp and x != seal2.get("sealingParty")
                        ]
                        if sp3_pool:
                            seal3["sealingParty"] = rng.choice(sp3_pool)
                    seals.append(seal3)
            entry["seals"] = seals
        if eff_size_cat is not None:
            entry["sizeCategory"] = eff_size_cat
        if eff_type_cat is not None:
            entry["typeCategory"] = eff_type_cat
        elif type_desc is not None and eff_size_cat is None:
            entry["typeDescription"] = type_desc
        if has_numeric_vgm:
            # Tare belongs to equipment. Packed mass must wait for the cargo declaration.
            tare_by_id[eq_id] = _synth_ctr_tare_kg(entry, random.Random(rng.random()))
            vgm_dp[eq_id] = rng.choice([0, 1, 2])
        if emit_reefer_temp and temp_c is not None:
            if temp_unit == "fahrenheit":
                t_val = round(float(temp_c) * 9.0 / 5.0 + 32.0, 1)
                entry["temperatureSetpoint"] = {"value": t_val, "unit": "fahrenheit"}
            else:
                entry["temperatureSetpoint"] = {"value": float(temp_c), "unit": "celsius"}
        out.append(entry)
    return out, tare_by_id, vgm_dp


def sample_r35_document_spec(
    *,
    seed: int,
    phrase_bank: Mapping[str, Any] | None = None,
    form_style_override: str | None = None,
) -> tuple[LayoutCondition, dict[str, Any], dict[str, Any]]:
    """Sample a paired `(LayoutCondition, scenario_dict, render_meta)` matching Real-600 marginals.

    Returns:
      - `condition`: Flow `LayoutCondition` driving Stage 1 + Stage 2b multi-page layout generation.
      - `scenario`: Pure R35 scenario dict ready for `compile_flow_document_to_html`.
      - `render_meta`: Rasterization/scan profile (`dpi`, `scan_mode`, `carrier_scac`, etc.).
    """
    rng = random.Random(seed)
    pb = phrase_bank if phrase_bank is not None else load_carrier_phrase_bank()
    ports_by_cc = _load_ports_by_country()
    dg_records = _load_maritime_dg()

    # 1. Sample macro Flow condition matched to Real-600 marginals
    # Assigning a form must not shift the shipment draws for the same seed.
    sampled_style = rng.choices(
        ["ruled_grid", "semi_ruled", "open_text"], weights=[0.54, 0.28, 0.18], k=1
    )[0]
    form_style = sampled_style if form_style_override is None else form_style_override
    carrier_tier = rng.choices(
        ["major_liner", "regional_liner", "forwarder_hbl", "nvocc"],
        weights=[0.40, 0.24, 0.20, 0.16],
        k=1,
    )[0]
    page_bucket = rng.choices(["1_page", "2_page", "3plus_page"], weights=[0.39, 0.38, 0.23], k=1)[
        0
    ]
    preferred_total_pages: int | None = None
    if page_bucket == "3plus_page":
        # Boost 4-page (~5.5% overall) and 5-page (~3.0% overall) cleanly for full page_embed[1..5] coverage!
        p_ext = rng.random()
        if p_ext < 0.13:
            preferred_total_pages = 5
        elif p_ext < 0.35:
            preferred_total_pages = 4
    container_bucket = rng.choices(
        ["0_ctr", "1_ctr", "2_4_ctr", "5plus_ctr"],
        weights=[0.12, 0.45, 0.23, 0.20],
        k=1,
    )[0]
    # Multi-container 5+ shipments always use 2-5 pages so container lists never jam onto Page 0
    if container_bucket == "5plus_ctr" and page_bucket == "1_page":
        page_bucket = "2_page"
    # Split c0 into authentic real-world sub-regimes: ~48% short (<3,000-char) 1-page non-RoRo general/loose cargo
    # (matching Real 11/20!) vs ~52% heavy breakbulk/RoRo (with uncapped mass/volume >28t/68m3 matching Real 10/20!).
    c0_rng = random.Random(seed ^ 0xC05407)
    c0_short_non_roro = bool(container_bucket == "0_ctr" and c0_rng.random() < 0.48)
    if c0_short_non_roro:
        page_bucket = "1_page"
        preferred_total_pages = 1
    # Production serving destination mix: ~62% UAE (primary live market), ~22% Egypt (NAFEZA/ACID), ~16% diverse global
    corridor = rng.choices(["uae", "egypt_acid", "other"], weights=[0.62, 0.22, 0.16], k=1)[0]

    # Sample open-vocabulary carrier (85% procedural >10^5 combos, 15% curated bank) to eliminate carrier memorization!
    cities_by_cc = load_geonames_cities()
    if rng.random() < 0.85:
        carrier = sample_open_vocab_carrier(carrier_tier, rng, cities_by_cc=cities_by_cc)
    else:
        tier_carriers = [c for c in pb["synthetic_carriers"] if c["carrier_tier"] == carrier_tier]
        carrier = rng.choice(tier_carriers or pb["synthetic_carriers"])
    unbranded_logo_only = rng.random() < 0.024
    if unbranded_logo_only:
        carrier_placement_style = "unbranded"
    else:
        # Calibrated to Real Val-60 (~50% footer-only legal entity behind short header brand or unbranded banner!)
        carrier_placement_style = rng.choices(
            ["brand_logo_plus_sig_legal", "header_and_sig", "header_only", "signature_only"],
            weights=[0.36, 0.24, 0.20, 0.20],
            k=1,
        )[0]
    carrier_in_signature_only = carrier_placement_style == "signature_only"

    # Document type & negotiability calibrated to REAL-149 (keep HOUSE/MASTER <= 2% overall!)
    if carrier_tier == "forwarder_hbl":
        doc_type = rng.choices(
            [
                "BILL_OF_LADING",
                "HOUSE_BILL_OF_LADING",
                "MULTIMODAL_TRANSPORT_DOCUMENT",
                "SEA_WAYBILL",
            ],
            weights=[0.74, 0.05, 0.09, 0.12],
            k=1,
        )[0]
    else:
        doc_type = rng.choices(
            [
                "BILL_OF_LADING",
                "SEA_WAYBILL",
                "MULTIMODAL_TRANSPORT_DOCUMENT",
                "MASTER_BILL_OF_LADING",
            ],
            weights=[0.74, 0.21, 0.04, 0.01],
            k=1,
        )[0]

    if doc_type == "SEA_WAYBILL":
        negotiability = "non_negotiable"
        num_orig: int | None = 0 if rng.random() < 0.76 else None
    else:
        negotiability = "negotiable" if rng.random() < 0.17 else "non_negotiable"
        if negotiability == "negotiable":
            num_orig = (
                rng.choices([3, 1, 2], weights=[0.88, 0.08, 0.04], k=1)[0]
                if rng.random() < 0.82
                else None
            )
        else:
            num_orig = (
                rng.choices([3, 1, 2, 0], weights=[0.78, 0.06, 0.03, 0.13], k=1)[0]
                if rng.random() < 0.81
                else None
            )

    cond = LayoutCondition(
        carrier_tier="forwarder_hbl" if carrier_tier == "nvocc" else carrier_tier,
        page_bucket=page_bucket,
        container_bucket=container_bucket,
        negotiability=negotiability,
        corridor=corridor,
        form_style=form_style,
    )

    # 2. Sample origin/destination trading countries & open-vocabulary unique companies (ZERO memorization!)
    companies_by_cc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for co in pb["companies"]:
        companies_by_cc[co["country_code"]].append(co)
    all_ccs = sorted(_COUNTRY_NAMES.keys())

    def _pick_weighted_cc(pool: list[str], *, is_origin: bool = False) -> str:
        weights = [
            (6.0 if (is_origin and c == "CN") else (2.0 if c in MAJOR_TRADING_COUNTRIES else 1.0))
            for c in pool
        ]
        return rng.choices(pool, weights=weights, k=1)[0]

    if corridor == "uae":
        dest_cc = "AE"
        orig_cc = _pick_weighted_cc([c for c in all_ccs if c not in ("AE", "EG")], is_origin=True)
    elif corridor == "egypt_acid":
        dest_cc = "EG"
        orig_cc = _pick_weighted_cc([c for c in all_ccs if c != "EG"], is_origin=True)
    else:
        dest_cc = _pick_weighted_cc([c for c in all_ccs if c not in ("AE", "EG")])
        orig_cc = _pick_weighted_cc(
            [c for c in all_ccs if c not in (dest_cc, "EG")], is_origin=True
        )

    def _draw_company(
        cc_code: str,
        *,
        exclude_name: str = "",
        include_cty_prob: float = 0.80,
        mixed_name_prob: float = 0.08,
        mixed_addr_prob: float = 0.10,
        logistics: bool = False,
    ) -> dict[str, Any]:
        # 92% procedural open-vocab (10^8 unique companies using GeoNames cities), 8% curated bank
        if rng.random() < 0.08 and companies_by_cc.get(cc_code):
            cands = [c for c in companies_by_cc[cc_code] if c["name"] != exclude_name]
            if cands:
                picked = dict(rng.choice(cands))
                addr_u = str(picked.get("address_line") or "").upper()
                cty_u = str(picked.get("country") or "").upper()
                picked["country_printed_in_addr"] = bool(
                    cty_u
                    and (
                        cty_u in addr_u
                        or any(
                            s in addr_u
                            for s in ("UAE", "U.A.E", "USA", "U.S.A", "UK", "U.K", "KSA", "KOREA")
                        )
                    )
                )
                return picked
        mixed_nm = rng.random() < mixed_name_prob
        mixed_ad = mixed_nm or (rng.random() < mixed_addr_prob)
        for _ in range(4):
            co_gen = sample_open_vocab_company(
                cc_code,
                rng,
                cities_by_cc=cities_by_cc,
                mixed_case_name=mixed_nm,
                mixed_case_addr=mixed_ad,
                include_cty_prob=include_cty_prob,
                logistics=logistics,
            )
            if co_gen["name"] != exclude_name:
                return co_gen
        return co_gen

    # v30: Break spurious route->party-country shortcut (~7.5% third-country trading-hub shipper,
    # ~2.2% third-country trade-finance consignee with distinct dest-country notify, ~16% dest-country forwarder!)
    cb_rng = random.Random(seed ^ 0x563330)
    _TRADING_HUB_CCS = ("CH", "AE", "SG", "HK", "GB", "NL", "US")
    shipper_cc = orig_cc
    if cb_rng.random() < 0.075:
        hub_cands = [
            c for c in _TRADING_HUB_CCS if c != orig_cc and c != dest_cc and c in _COUNTRY_NAMES
        ]
        if hub_cands:
            shipper_cc = cb_rng.choice(hub_cands)

    consignee_cc = dest_cc
    cross_border_consignee = False
    if cb_rng.random() < 0.022:
        cb_cands = [
            c
            for c in ("AE", "GB", "CH", "SG", "HK")
            if c != dest_cc and c != orig_cc and c in _COUNTRY_NAMES
        ]
        if cb_cands:
            consignee_cc = cb_rng.choice(cb_cands)
            cross_border_consignee = True

    shipper_co = _draw_company(shipper_cc, include_cty_prob=0.76)
    consignee_co = _draw_company(
        consignee_cc, exclude_name=shipper_co["name"], include_cty_prob=0.86
    )

    fax_distractors: dict[str, str] = {}
    party_meta: dict[str, dict[str, Any]] = {}

    def _record_party_meta(role_key: str, co: Mapping[str, Any], p_obj: Mapping[str, Any]) -> None:
        party_meta[role_key] = {
            "cc": str(co.get("country_code") or "GB").upper(),
            "country": str(co.get("country") or ""),
            "city": str(co.get("city") or ""),
            "country_printed_in_addr": bool(co.get("country_printed_in_addr", True)),
            "target_has_country": bool(p_obj.get("country")),
        }

    def make_party(
        co: Mapping[str, Any],
        *,
        role_key: str,
        add_id_prob: float,
        cd_prob: float,
        email_given_cd: float = 0.36,
        contact_given_cd: float = 0.16,
        web_given_cd: float = 0.04,
        party_rng: random.Random | None = None,
    ) -> dict[str, Any]:
        p_rng = party_rng or rng
        p_obj: dict[str, Any] = {
            "name": co["name"],
            "addressLine": co["address_line"],
        }
        # Ground party.country STRICTLY in printed addressLine (ZERO unprinted inference -> matches Val-60 0%!)
        cty_printed = bool(co.get("country_printed_in_addr", True))
        if cty_printed:
            p_obj["country"] = co["country"]
        cc_co = str(co.get("country_code") or "GB")
        # Gate contactDetails to Real-Train-600 marginals PLUS authentic sparse subsets
        # (website-only, contactName-only, phone+web, email+web) whose prior 0% support directly
        # caused UNC brace-depth crashes on real bills like Ext[44] (`deliveryAgent.websiteUrls`)!
        c_det: dict[str, Any] = {}
        if p_rng.random() < cd_prob:
            sp_cd_roll = p_rng.random()
            if (
                co.get("website")
                and role_key in ("deliveryAgent", "forwardingAgent", "consignee", "notify")
                and sp_cd_roll < 0.035
            ):
                c_det["websiteUrls"] = [str(co["website"])]
            elif co.get("contact_name") and sp_cd_roll < 0.060:
                c_det["contactName"] = co["contact_name"]
            else:
                has_phone = bool(co.get("phone")) and (p_rng.random() < 0.94)
                if has_phone:
                    phones = [str(co["phone"])]
                    # Match Real-Train-600 multi-phone rate (~18% 2 phones, ~5% 3 phones!)
                    p_multi = p_rng.random()
                    if p_multi < 0.23:
                        p2 = str(co.get("phone2") or synth_phone_number(cc_co, p_rng))
                        if p2 not in phones:
                            phones.append(p2)
                    if p_multi < 0.05:
                        p3 = synth_phone_number(cc_co, p_rng)
                        if p3 not in phones:
                            phones.append(p3)
                    c_det["phoneNumbers"] = phones
                    # ~48% of parties with phone also print a realistic FAX distractor line (excluded from phoneNumbers per policy!)
                    if p_rng.random() < 0.48:
                        fax_distractors[role_key] = str(
                            co.get("fax") or synth_phone_number(cc_co, p_rng)
                        )
                if co.get("contact_name") and has_phone and p_rng.random() < contact_given_cd:
                    c_det["contactName"] = co["contact_name"]
                if co.get("email") and ((not has_phone) or p_rng.random() < email_given_cd):
                    emails = [str(co["email"])]
                    if co.get("email2") and p_rng.random() < 0.08:
                        emails.append(str(co["email2"]))
                    c_det["emailAddresses"] = emails
                eff_web_p = max(
                    web_given_cd, 0.10 if role_key in ("deliveryAgent", "forwardingAgent") else 0.06
                )
                if (
                    co.get("website")
                    and (has_phone or c_det.get("emailAddresses"))
                    and p_rng.random() < eff_web_p
                ):
                    c_det["websiteUrls"] = [str(co["website"])]
        if c_det:
            p_obj["contactDetails"] = c_det
        if p_rng.random() < add_id_prob:
            pid_rng = random.Random(p_rng.getrandbits(32))
            p_obj["partyIdentifiers"] = _synth_party_identifiers(cc_co, pid_rng, role_key=role_key)
        return p_obj

    shipper_obj = make_party(
        shipper_co,
        role_key="shipper",
        add_id_prob=0.80,
        cd_prob=0.35,
        email_given_cd=0.32,
        contact_given_cd=0.14,
    )
    # Match REAL-149 (~3% addressless/name-only shippers, incl. occasional `name -> partyIdentifiers`!)
    if not shipper_obj.get("contactDetails") and rng.random() < 0.05:
        shipper_obj.pop("addressLine", None)
        shipper_obj.pop("country", None)
    _record_party_meta("shipper", shipper_co, shipper_obj)
    bare_to_order_consignee = (
        (not cross_border_consignee) and negotiability == "negotiable" and rng.random() < 0.24
    )
    # Bug B2 fix: Realistic LC Trade-Finance Bank consignees (~7-8% matching Val-60 8.3% & Val-Ext-89 12.4%
    # combined with bare TO ORDER!), using isolated sub-RNG so existing deterministic streams stay stable.
    bank_rng = random.Random(seed ^ 0xBA4C01)
    bank_consignee = bool(
        (not cross_border_consignee)
        and (not bare_to_order_consignee)
        and (
            (negotiability == "negotiable" and bank_rng.random() < 0.48)
            or (negotiability == "non_negotiable" and bank_rng.random() < 0.025)
        )
    )
    _trade_banks: dict[str, tuple[tuple[str, str], ...]] = {
        "EG": (
            ("NATIONAL BANK OF EGYPT", "NBEGEGCXXXX"),
            ("ABU DHABI ISLAMIC BANK - EGYPT", "ABUDEGCXXXX"),
            ("CREDIT AGRICOLE EGYPT (CAE)", "AGRIEGCXXXX"),
            ("COMMERCIAL INTERNATIONAL BANK (CIB)", "CIBEEGCXXXX"),
            ("BANQUE MISR", "BMISEGCXXXX"),
            ("ATTIJARIWAFA BANK EGYPT", "BCMAEGCXXXX"),
            ("SOCIETE ARABE INTERNATIONALE DE BANQUE, EGYPT", "SAIBEGCXXXX"),
            ("QATAR NATIONAL BANK ALAHLI", "QNBAEGCXXXX"),
        ),
        "AE": (
            ("EMIRATES NBD BANK PJSC", "EBILAEADXXX"),
            ("FIRST ABU DHABI BANK PJSC", "NBADAEAAXXX"),
            ("ABU DHABI COMMERCIAL BANK", "ADCBAEAAXXX"),
            ("MASHREQBANK PSC", "BOMLAEADXXX"),
            ("DUBAI ISLAMIC BANK", "DUIBAEADXXX"),
            ("HSBC BANK MIDDLE EAST LIMITED", "BBMEAEADXXX"),
        ),
    }
    if bare_to_order_consignee:
        consignee_obj = None
    elif bank_consignee:
        b_pool = _trade_banks.get(
            dest_cc,
            (
                (f"STANDARD CHARTERED BANK ({_COUNTRY_NAMES[dest_cc]})", f"SCBL{dest_cc}XX"),
                (f"HSBC BANK ({_COUNTRY_NAMES[dest_cc]})", f"HSBC{dest_cc}XX"),
                (f"CITIBANK N.A. ({_COUNTRY_NAMES[dest_cc]})", f"CITI{dest_cc}XX"),
            ),
        )
        b_name, b_swift = bank_rng.choice(b_pool)
        bank_co = sample_open_vocab_company(
            dest_cc, bank_rng, mixed_case_name=False, mixed_case_addr=bank_rng.random() < 0.20
        )
        bank_co["name"] = b_name if bank_rng.random() < 0.75 else b_name.title()
        consignee_obj = make_party(
            bank_co,
            role_key="consignee",
            add_id_prob=0.0,
            cd_prob=0.22,
            email_given_cd=0.25,
            contact_given_cd=0.08,
            party_rng=bank_rng,
        )
        if bank_rng.random() < 0.10:
            consignee_obj["partyIdentifiers"] = [
                {"identifierType": "OTHER_PARTY_IDENTIFIER", "value": b_swift}
            ]
        _record_party_meta("consignee", bank_co, consignee_obj)
    else:
        consignee_obj = make_party(
            consignee_co,
            role_key="consignee",
            add_id_prob=0.82,
            cd_prob=0.46,
            email_given_cd=0.38,
            contact_given_cd=0.18,
        )
        _record_party_meta("consignee", consignee_co, consignee_obj)

    # Match Real-600 empirical notify distribution:
    # ~25% {"sameAs": "consignee"}, ~48% explicit repeated consignee company (named==cng!),
    # ~25% distinct 3rd-party notify (incl. ~4% third-country notify), ~2% omitted, and ~5.5% 2-notify-party docs.
    # When consignee is bare TO ORDER, a Bank, or cross-border, notify MUST be the dest_cc Importer!
    notify_parties: list[dict[str, Any]]
    notify_mode = "none"
    if bare_to_order_consignee or bank_consignee:
        eg_bank_acid = bool(bank_consignee and (dest_cc == "EG" or corridor == "egypt_acid"))
        np_item = make_party(
            consignee_co,
            role_key="notify",
            add_id_prob=1.0 if eg_bank_acid else 0.90,
            cd_prob=0.56,
            email_given_cd=0.38,
            contact_given_cd=0.16,
            party_rng=bank_rng if bank_consignee else rng,
        )
        # Ensure narrow Bank + ACID + 9-digit Importer TIN coverage (matching real Val[20] & Ext[7,30,57,74,76,87])
        if eg_bank_acid:
            eg_tins = [
                pid
                for pid in (np_item.get("partyIdentifiers") or [])
                if pid.get("identifierType") == "TAX_IDENTIFICATION_NUMBER"
                and len(re.sub(r"\D+", "", str(pid.get("value") or ""))) == 9
            ]
            if not eg_tins:
                np_item["partyIdentifiers"] = [
                    {
                        "identifierType": "TAX_IDENTIFICATION_NUMBER",
                        "value": "".join(str(bank_rng.randint(0, 9)) for _ in range(9)),
                    }
                ]
        np_item["sameAs"] = None
        notify_parties = [np_item]
        notify_mode = "distinct"
        _record_party_meta("notify", consignee_co, np_item)
    elif cross_border_consignee:
        dest_notify = _draw_company(dest_cc, exclude_name=consignee_co["name"])
        np_item = make_party(
            dest_notify,
            role_key="notify",
            add_id_prob=0.58,
            cd_prob=0.54,
            email_given_cd=0.36,
            contact_given_cd=0.16,
        )
        np_item["sameAs"] = None
        notify_parties = [np_item]
        notify_mode = "distinct"
        _record_party_meta("notify", dest_notify, np_item)
    else:
        np_roll = rng.random()
        if np_roll < 0.25:
            notify_parties = [{"sameAs": "consignee"}]
            notify_mode = "same_as"
        elif np_roll < 0.73:
            # Decoupled repeated-party contact declaration: draw canonical company contacts ONCE
            # and mirror identical contacts ~85% of the time (matching Real Val+Ext 29/33 = 87.9%
            # and phones 28/28!), with ~15% legitimately distinct local-office phone/subset.
            np_item = make_party(
                consignee_co,
                role_key="notify",
                add_id_prob=0.0,
                cd_prob=0.0,
                email_given_cd=0.0,
                contact_given_cd=0.0,
            )
            rep_cd_rng = random.Random(rng.getrandbits(32))
            if isinstance(consignee_obj, dict) and consignee_obj.get("contactDetails"):
                rc_roll = rep_cd_rng.random()
                if rc_roll < 0.84:
                    # Identical mirrored contacts (~84%, matching Real Val+Ext 28/32 = 87.5%!)
                    np_item["contactDetails"] = copy.deepcopy(consignee_obj["contactDetails"])
                elif rc_roll < 0.94:
                    # Distinct local-office phone on notify
                    np_item["contactDetails"] = {
                        "phoneNumbers": [synth_phone_number(dest_cc, rep_cd_rng)]
                    }
                else:
                    # Rare consignee-only contact (~6%)
                    pass
            elif rep_cd_rng.random() < 0.22:
                # Authentic notify-only contact when consignee box lacks contacts (matches real 4/32!)
                np_item["contactDetails"] = {
                    "phoneNumbers": [synth_phone_number(dest_cc, rep_cd_rng)]
                }
            if (
                isinstance(consignee_obj, dict)
                and consignee_obj.get("partyIdentifiers")
                and rng.random() < 0.38
            ):
                np_item["partyIdentifiers"] = [dict(x) for x in consignee_obj["partyIdentifiers"]]
            np_item["sameAs"] = None
            notify_parties = [np_item]
            notify_mode = "repeated_consignee"
            _record_party_meta("notify", consignee_co, np_item)
        elif np_roll < 0.98:
            notify_cc = dest_cc
            if cb_rng.random() < 0.14:
                n_cands = [
                    c
                    for c in ("CH", "GB", "NL", "SG", "AE")
                    if c != dest_cc and c != orig_cc and c in _COUNTRY_NAMES
                ]
                if n_cands:
                    notify_cc = cb_rng.choice(n_cands)
            alt_notify = _draw_company(notify_cc, exclude_name=consignee_co["name"])
            np_item = make_party(
                alt_notify,
                role_key="notify",
                add_id_prob=0.46,
                cd_prob=0.52,
                email_given_cd=0.36,
                contact_given_cd=0.16,
            )
            np_item["sameAs"] = None
            notify_parties = [np_item]
            notify_mode = "distinct"
            _record_party_meta("notify", alt_notify, np_item)
        else:
            notify_parties = []
            notify_mode = "none"
        if (
            len(notify_parties) == 1
            and not notify_parties[0].get("sameAs")
            and rng.random() < 0.055
        ):
            alt_notify2 = _draw_company(
                dest_cc, exclude_name=str(notify_parties[0].get("name") or "")
            )
            np_item2 = make_party(
                alt_notify2,
                role_key="notify2",
                add_id_prob=0.0,
                cd_prob=0.42,
                email_given_cd=0.32,
                contact_given_cd=0.12,
            )
            np_item2["sameAs"] = None
            notify_parties.append(np_item2)
            _record_party_meta("notify2", alt_notify2, np_item2)

    parties: dict[str, Any] = {"shipper": shipper_obj}
    if consignee_obj is not None:
        parties["consignee"] = consignee_obj
    if notify_parties:
        parties["notifyParties"] = notify_parties
    # Calibrated strictly to Real-600 (47.7%) & Val-60 (48.3%) — eliminates 31.5% deliveryAgent FP rate!
    if rng.random() < 0.48:
        del_co = _draw_company(
            dest_cc,
            exclude_name=consignee_co["name"],
            logistics=True,
            mixed_name_prob=0.22,
            mixed_addr_prob=0.32,
        )
        parties["deliveryAgent"] = make_party(
            del_co,
            role_key="deliveryAgent",
            add_id_prob=0.16,
            cd_prob=0.86,
            email_given_cd=0.36,
            contact_given_cd=0.30,
            web_given_cd=0.05,
        )
        _record_party_meta("deliveryAgent", del_co, parties["deliveryAgent"])
    if rng.random() < 0.13:
        # Match REAL-149 (~16% destination-side forwardingAgent, ~84% origin-side!)
        fwd_cc = dest_cc if rng.random() < 0.16 else orig_cc
        da_ex = str((parties.get("deliveryAgent") or {}).get("name") or "")
        fwd_exclude = da_ex if (fwd_cc == dest_cc and da_ex) else shipper_co["name"]
        fwd_co = _draw_company(
            fwd_cc,
            exclude_name=fwd_exclude,
            logistics=True,
            mixed_name_prob=0.20,
            mixed_addr_prob=0.22,
        )
        parties["forwardingAgent"] = make_party(
            fwd_co,
            role_key="forwardingAgent",
            add_id_prob=0.15,
            cd_prob=0.28,
            email_given_cd=0.36,
            contact_given_cd=0.14,
            web_given_cd=0.06,
        )
        _record_party_meta("forwardingAgent", fwd_co, parties["forwardingAgent"])
    # Keep consolidator strictly rare (<=0.3%, matching 0.0% REAL-149 so forwardingAgents aren't misrouted!)
    if carrier_tier in ("forwarder_hbl", "nvocc") and rng.random() < 0.008:
        cons_co = _draw_company(orig_cc, exclude_name=shipper_co["name"], logistics=True)
        parties["consolidator"] = make_party(
            cons_co,
            role_key="consolidator",
            add_id_prob=0.0,
            cd_prob=0.22,
            email_given_cd=0.30,
            contact_given_cd=0.10,
            web_given_cd=0.0,
        )
        _record_party_meta("consolidator", cons_co, parties["consolidator"])

    # Authentic sparse non-shipper parties calibrated to real prevalence:
    # - consignee/forwardingAgent: ~4.5% addressless; deliveryAgent: ~1.5% addressless, ~0.8% nameless
    #   (matches real 3/91 addressless & 1/91 nameless DA, avoiding inflated 6.9% DA sparsity).
    # - Synchronize repeated_consignee notifyParties[0] so dropping consignee address/country NEVER
    #   orphans `notifyParties[0].country` when LLM/renderer emits a countryless address!
    omit_addr_rng = random.Random(seed ^ 0xAD07E55)
    for addr_role in ("consignee", "forwardingAgent", "deliveryAgent"):
        p_a = parties.get(addr_role)
        if not isinstance(p_a, dict) or (addr_role == "consignee" and bank_consignee):
            continue
        sp_p_roll = omit_addr_rng.random()
        addr_drop_p = 0.016 if addr_role == "deliveryAgent" else 0.045
        name_drop_p = 0.028 if addr_role == "deliveryAgent" else 0.080
        if p_a.get("name") and p_a.get("addressLine") and sp_p_roll < addr_drop_p:
            p_a.pop("addressLine", None)
            kept_cng_country = bool(
                addr_role == "consignee" and p_a.get("country") and omit_addr_rng.random() < 0.35
            )
            if not kept_cng_country:
                p_a.pop("country", None)
            if omit_addr_rng.random() < 0.45:
                p_a.pop("contactDetails", None)
                p_a.pop("partyIdentifiers", None)
            if (
                addr_role == "consignee"
                and notify_mode == "repeated_consignee"
                and notify_parties
                and isinstance(notify_parties[0], dict)
            ):
                notify_parties[0].pop("addressLine", None)
                if not kept_cng_country:
                    notify_parties[0].pop("country", None)
        elif (
            addr_role in ("deliveryAgent", "forwardingAgent")
            and p_a.get("name")
            and p_a.get("addressLine")
            and sp_p_roll < name_drop_p
        ):
            p_a.pop("name", None)
    if (
        notify_parties
        and isinstance(notify_parties[0], dict)
        and not notify_parties[0].get("sameAs")
        and notify_parties[0].get("name")
        and notify_parties[0].get("addressLine")
        and notify_mode != "repeated_consignee"
    ):
        np_sp_roll = omit_addr_rng.random()
        if np_sp_roll < 0.045:
            notify_parties[0].pop("addressLine", None)
            notify_parties[0].pop("country", None)
        elif (
            np_sp_roll < 0.075
            and len(notify_parties) >= 2
            and isinstance(notify_parties[1], dict)
            and notify_parties[1].get("addressLine")
        ):
            notify_parties[1].pop("name", None)

    # 3. Sample ports & route (strictly in orig_cc / dest_cc even when shipper/consignee is cross-border!)
    orig_city_fallback = (
        shipper_co["city"]
        if shipper_cc == orig_cc
        else (rng.choice(cities_by_cc.get(orig_cc) or ["SHANGHAI"]))
    )
    dest_city_fallback = (
        consignee_co["city"]
        if consignee_cc == dest_cc
        else (rng.choice(cities_by_cc.get(dest_cc) or ["DUBAI"]))
    )
    pol_name_raw = _pick_port(ports_by_cc, orig_cc, orig_city_fallback, rng)
    pod_name_raw = _pick_port(ports_by_cc, dest_cc, dest_city_fallback, rng)
    pol_name = _enrich_port_qualifier(pol_name_raw, orig_cc, rng)
    pod_name = _enrich_port_qualifier(pod_name_raw, dest_cc, rng)

    # Document-level route presentation conventions (matches Real-149: 90/92 identical repeated
    # places and 118/147 correlated country disclosure between POL & POD!).
    doc_show_country = rng.random() < 0.46
    doc_port_mixed_case = rng.random() < 0.14

    def _loc_entry(
        name: str,
        cc_code: str,
        *,
        country_prob: float,
        mixed_case_prob: float = 0.14,
        force_country: bool | None = None,
        force_mixed_case: bool | None = None,
    ) -> dict[str, str]:
        disp_name = name
        use_mixed = (
            force_mixed_case
            if force_mixed_case is not None
            else (mixed_case_prob > 0.0 and rng.random() < mixed_case_prob)
        )
        if use_mixed:
            # Preserve uppercase state/terminal codes inside parens or after comma (e.g. "Nhava Sheva (JNPT)")
            def _title_port_part(seg: str) -> str:
                if len(seg) <= 4 and seg.isupper():
                    return seg
                return seg.title()

            disp_name = re.sub(r"[A-Za-z]+", lambda m: _title_port_part(m.group(0)), name)
        d: dict[str, str] = {"name": disp_name}
        c_name = _COUNTRY_NAMES[cc_code]
        # Never emit redundant {"name": "SINGAPORE", "country": "SINGAPORE"} when HTML prints bare "SINGAPORE"!
        # v33c BUGFIX: Real Val-60 (272/272) + Val-Ext-89 (437/437) = 709/709 (100%) UPPERCASE canonical
        # country names in targets! Surface casing / ISO-2 abbreviations (BE/SA/UAE/Netherlands) are varied
        # strictly in html_realizer.py so targets stay 100% policy-canonical.
        show_cty = (
            force_country if force_country is not None else (rng.random() < country_prob)
        )
        if c_name.lower() not in disp_name.lower() and show_cty:
            d["country"] = c_name.upper()
        return d

    pol_show_cty = doc_show_country if rng.random() < 0.88 else (not doc_show_country)
    pod_show_cty = doc_show_country if rng.random() < 0.88 else (not doc_show_country)
    route: dict[str, Any] = {
        "portOfLoading": _loc_entry(
            pol_name,
            orig_cc,
            country_prob=0.46,
            force_country=pol_show_cty,
            force_mixed_case=doc_port_mixed_case,
        ),
        "portOfDischarge": _loc_entry(
            pod_name,
            dest_cc,
            country_prob=0.46,
            force_country=pod_show_cty,
            force_mixed_case=doc_port_mixed_case,
        ),
    }
    if rng.random() < 0.42:
        por_roll = rng.random()
        # Match Real-Train-600 empirical 49.4% placeOfReceipt == portOfLoading!
        if por_roll < 0.48:
            # Reuse the exact canonical location presentation ~97% of the time (Real-149: 38/39!)
            if rng.random() < 0.97:
                route["placeOfReceipt"] = dict(route["portOfLoading"])
            else:
                route["placeOfReceipt"] = _loc_entry(
                    pol_name,
                    orig_cc,
                    country_prob=0.50,
                    force_mixed_case=doc_port_mixed_case,
                )
        elif por_roll < 0.64:
            route["placeOfReceipt"] = _loc_entry(
                f"ICD {orig_city_fallback}",
                orig_cc,
                country_prob=0.50,
                force_country=doc_show_country,
                force_mixed_case=doc_port_mixed_case,
            )
        else:
            route["placeOfReceipt"] = _loc_entry(
                orig_city_fallback,
                orig_cc,
                country_prob=0.50,
                force_country=doc_show_country,
                force_mixed_case=doc_port_mixed_case,
            )
    final_dest_in_cargo = False
    if rng.random() < 0.40:
        fd_roll = rng.random()
        if fd_roll < 0.16:
            route["finalDestination"] = _loc_entry(
                dest_city_fallback,
                dest_cc,
                country_prob=0.50,
                force_country=doc_show_country,
                force_mixed_case=doc_port_mixed_case,
            )
        elif fd_roll < 0.22:
            # Dual route contrast (~2.4% overall, matching real doc_40e523d2 & doc_914a76d4):
            # placeOfDelivery in route box + FINAL DESTINATION bonded warehouse/inland hub in cargo remarks!
            if rng.random() < 0.82:
                route["placeOfDelivery"] = (
                    dict(route["portOfDischarge"])
                    if rng.random() < 0.97
                    else _loc_entry(
                        pod_name,
                        dest_cc,
                        country_prob=0.50,
                        force_mixed_case=doc_port_mixed_case,
                    )
                )
            else:
                route["placeOfDelivery"] = _loc_entry(
                    dest_city_fallback,
                    dest_cc,
                    country_prob=0.50,
                    force_country=doc_show_country,
                    force_mixed_case=doc_port_mixed_case,
                )
            bonded_hub = rng.choice(
                [
                    f"{dest_city_fallback} BONDED WAREHOUSE",
                    f"{dest_city_fallback} CFS",
                    f"{dest_city_fallback} INLAND DEPOT",
                    f"{dest_city_fallback} FREE ZONE",
                ]
            )
            route["finalDestination"] = {"name": bonded_hub}
            final_dest_in_cargo = True
        else:
            # Match Real-Train-600 empirical 88% placeOfDelivery == portOfDischarge (Real-149: 52/53 consistent!)
            if rng.random() < 0.82:
                route["placeOfDelivery"] = (
                    dict(route["portOfDischarge"])
                    if rng.random() < 0.97
                    else _loc_entry(
                        pod_name,
                        dest_cc,
                        country_prob=0.50,
                        force_mixed_case=doc_port_mixed_case,
                    )
                )
            else:
                route["placeOfDelivery"] = _loc_entry(
                    dest_city_fallback,
                    dest_cc,
                    country_prob=0.50,
                    force_country=doc_show_country,
                    force_mixed_case=doc_port_mixed_case,
                )
    if rng.random() < 0.068:
        ts_name, ts_country = rng.choice(_TRANSSHIPMENT_HUBS)
        if ts_name not in (pol_name, pod_name):
            ts_obj: dict[str, str] = {"name": ts_name}
            if ts_country.lower() not in ts_name.lower() and rng.random() < 0.45:
                ts_obj["country"] = ts_country
            route["transshipmentPort"] = ts_obj

    # 4. Sample open-vocabulary commodity, DG record, physical state, & containers COHERENTLY!
    # Fix D1: When `want_dg` is True, select the DG record FIRST and bind HS codes, physical state,
    # packaging family, and container type directly to the DG cargo — NEVER overwrite a non-DG
    # commodity while retaining stale HS codes or incompatible bales/tanks!
    is_bb = container_bucket == "0_ctr"
    want_reefer = (not is_bb) and (rng.random() < 0.075)
    want_dg = (not want_reefer) and (rng.random() < 0.068)
    comm = dict(
        sample_open_vocab_commodity(
            is_reefer=want_reefer,
            is_breakbulk=bool(is_bb and not c0_short_non_roro),
            is_dg=want_dg,
            rng=rng,
            phrase_bank_commodities=list(pb.get("commodities") or []),
        )
    )

    dg_list: list[dict[str, Any]] = []
    dg_meta: dict[str, Any] | None = None
    goods_desc = comm["description"]
    _DG_HS_BY_UN: dict[str, list[str]] = {
        "2910": ["284440"],
        "2912": ["284440"],
        "2915": ["284440"],
        "3077": ["382499"],
        "3082": ["382499"],
        "3480": ["850760"],
        "3481": ["850760"],
        "3171": ["870380"],
        "2211": ["390311"],
        "3268": ["870895"],
    }
    _DG_HS_BY_HAZARD: dict[str, list[str]] = {
        "FLAMMABLE_LIQUIDS": ["290511", "320890", "271012"],
        "CORROSIVE_SUBSTANCES": ["280700", "281512", "291521"],
        "TOXIC_AND_INFECTIOUS_SUBSTANCES": ["292690", "380891", "283711"],
        "OXIDIZING_SUBSTANCES_AND_ORGANIC_PEROXIDES": ["284700", "282911", "283421"],
        "FLAMMABLE_SOLIDS": ["250300", "280470", "360690"],
        "GASES": ["290349", "281121", "271119"],
        "EXPLOSIVES": ["360200", "360490"],
        "RADIOACTIVE_MATERIAL": ["284440"],
        "MISCELLANEOUS_DANGEROUS_SUBSTANCES_AND_ARTICLES": ["382499"],
    }
    if want_dg:
        dg_roll = rng.random()
        if dg_roll < 0.06:
            dg_rec = {
                "unNumber": rng.choice(["2915", "2910", "2912"]),
                "hazardCategory": "RADIOACTIVE_MATERIAL",
                "subsidiaryHazardCategories": [],
                "packingGroupCategory": None,
                "properShippingName": "RADIOACTIVE MATERIAL, TYPE A PACKAGE",
            }
        elif dg_roll < 0.21:
            dg_rec = rng.choice(
                [
                    {
                        "unNumber": "3077",
                        "hazardCategory": "MISCELLANEOUS_DANGEROUS_SUBSTANCES_AND_ARTICLES",
                        "subsidiaryHazardCategories": [],
                        "packingGroupCategory": "LOW_DANGER",
                        "properShippingName": "ENVIRONMENTALLY HAZARDOUS SUBSTANCE, SOLID, N.O.S.",
                    },
                    {
                        "unNumber": "3082",
                        "hazardCategory": "MISCELLANEOUS_DANGEROUS_SUBSTANCES_AND_ARTICLES",
                        "subsidiaryHazardCategories": [],
                        "packingGroupCategory": "LOW_DANGER",
                        "properShippingName": "ENVIRONMENTALLY HAZARDOUS SUBSTANCE, LIQUID, N.O.S.",
                    },
                    {
                        "unNumber": "3480",
                        "hazardCategory": "MISCELLANEOUS_DANGEROUS_SUBSTANCES_AND_ARTICLES",
                        "subsidiaryHazardCategories": [],
                        "packingGroupCategory": None,
                        "properShippingName": "LITHIUM ION BATTERIES",
                    },
                    {
                        "unNumber": "3481",
                        "hazardCategory": "MISCELLANEOUS_DANGEROUS_SUBSTANCES_AND_ARTICLES",
                        "subsidiaryHazardCategories": [],
                        "packingGroupCategory": None,
                        "properShippingName": "LITHIUM ION BATTERIES PACKED WITH EQUIPMENT",
                    },
                    {
                        "unNumber": "3171",
                        "hazardCategory": "MISCELLANEOUS_DANGEROUS_SUBSTANCES_AND_ARTICLES",
                        "subsidiaryHazardCategories": [],
                        "packingGroupCategory": None,
                        "properShippingName": "BATTERY-POWERED VEHICLE",
                    },
                    {
                        "unNumber": "2211",
                        "hazardCategory": "MISCELLANEOUS_DANGEROUS_SUBSTANCES_AND_ARTICLES",
                        "subsidiaryHazardCategories": [],
                        "packingGroupCategory": "LOW_DANGER",
                        "properShippingName": "POLYMERIC BEADS, EXPANDABLE",
                    },
                    {
                        "unNumber": "3268",
                        "hazardCategory": "MISCELLANEOUS_DANGEROUS_SUBSTANCES_AND_ARTICLES",
                        "subsidiaryHazardCategories": [],
                        "packingGroupCategory": None,
                        "properShippingName": "SAFETY DEVICES, ELECTRICALLY INITIATED",
                    },
                ]
            )
        else:
            dg_rec = rng.choice(dg_records)
        dg_item: dict[str, Any] = {
            "unNumber": dg_rec["unNumber"],
            "hazardCategory": dg_rec["hazardCategory"],
        }
        sub_haz = [
            str(s)
            for s in (dg_rec.get("subsidiaryHazardCategories") or [])
            if str(s) and str(s) != dg_rec["hazardCategory"]
        ]
        if not sub_haz and rng.random() < 0.25:
            sub_cand = rng.choice(
                [
                    c
                    for c in (
                        "CORROSIVE_SUBSTANCES",
                        "TOXIC_AND_INFECTIOUS_SUBSTANCES",
                        "FLAMMABLE_LIQUIDS",
                        "OXIDIZING_SUBSTANCES_AND_ORGANIC_PEROXIDES",
                    )
                    if c != dg_rec["hazardCategory"]
                ]
            )
            sub_haz = [sub_cand]
        if sub_haz:
            dg_item["subsidiaryHazardCategories"] = list(dict.fromkeys(sub_haz))[:2]
        if dg_rec.get("packingGroupCategory"):
            dg_item["packingGroupCategory"] = dg_rec["packingGroupCategory"]
        if dg_rec["hazardCategory"] == "FLAMMABLE_LIQUIDS":
            dg_item["flashPoint"] = {
                "temperature": {"value": round(rng.uniform(12.0, 52.0), 1), "unit": "celsius"}
            }
        dg_list.append(dg_item)
        dg_meta = {
            "unNumber": dg_rec["unNumber"],
            "hazardCategory": dg_rec["hazardCategory"],
            "properShippingName": dg_rec["properShippingName"],
        }
        psn_u = str(dg_rec["properShippingName"]).upper()
        goods_desc = f"{dg_rec['properShippingName']} - INDUSTRIAL CHEMICAL CARGO"
        # Replace stale HS codes with DG-consistent HS6 codes!
        un_str = str(dg_rec["unNumber"])
        if un_str in _DG_HS_BY_UN:
            comm["hs_codes"] = list(_DG_HS_BY_UN[un_str])
        else:
            haz_pool = _DG_HS_BY_HAZARD.get(str(dg_rec["hazardCategory"]), ["382499"])
            comm["hs_codes"] = [rng.choice(haz_pool)]
        # Replacing a source unit changes the demand and physical envelope too.
        # An explicit SOLID declaration takes precedence over a name containing
        # e.g. ACID. These are synthetic packaging options, not a DG lookup.
        dg_is_liquid = dg_rec["hazardCategory"] == "FLAMMABLE_LIQUIDS" or (
            not re.search(r"\bSOLIDS?\b", psn_u)
            and any(
                word in psn_u
                for word in (
                    "LIQUID", "SOLUTION", "SOLVENT", "ACID", "FUEL",
                    "OIL", "PAINT", "RESIN", "ALCOHOL",
                )
            )
        )
        if dg_rec["hazardCategory"] == "GASES":
            replace_commodity_package(comm, "CYLINDER")
        elif dg_is_liquid:
            replace_commodity_package(
                comm, rng.choice(["DRUM", "INTERMEDIATE_BULK_CONTAINER", "JERRICAN", "BUCKET"])
            )
        elif un_str == "3171":
            replace_commodity_package(comm, "VEHICLE")
        elif comm["package_family"] in (
            "BALE", "ROLL", "VEHICLE", "COIL", "BUNDLE", "SHEET",
            "UNPACKAGED", "BULK", "FLEXITANK", "FLEXIBAG", "TANK",
        ):
            replace_commodity_package(
                comm, rng.choice(["DRUM", "BAG", "CARTON", "CRATE", "BOX", "PALLET"])
            )

    # A packed declaration (drums, cylinders, IBCs etc.) occupies equipment
    # as discrete units. The generic "CHEMICAL CARGO" suffix is no evidence
    # for loose liquid bulk or a pressurized tank.
    desc_upper = goods_desc.upper()
    if want_dg:
        cargo_state = "solid_packaged"
    elif any(
        k in desc_upper
        for k in (
            "LIQUID",
            "BASE OIL",
            "GLYCOL",
            "LUBRICANT",
            "LATEX",
            "SOLVENT",
            "JUICE CONCENTRATE",
            "SYRUP",
            "ETHANOL",
        )
    ):
        cargo_state = "liquid_bulk"
    elif any(k in desc_upper for k in ("GRAIN", "WHEAT", "BARLEY", "PELLET", "GRANULAR", "POWDER", "COKE", "COAL", "UREA", "CEMENT", "ORE", "SAND", "CLINKER", "RESIN")):
        cargo_state = "dry_bulk"
    elif any(k in desc_upper for k in ("TURBINE", "EXCAVATOR", "TRANSFORMER", "MACHINERY", "CRANE", "GENERATOR", "STEEL COIL", "STEEL BEAM", "BOILER", "LOCOMOTIVE", "TRACTOR")):
        cargo_state = "heavy_machinery"
    else:
        cargo_state = "solid_packaged"

    n_ctrs = (
        0
        if container_bucket == "0_ctr"
        else (
            1
            if container_bucket == "1_ctr"
            else (
                rng.randint(2, 4)
                if container_bucket == "2_4_ctr"
                else (
                    rng.randint(12, 22)
                    if preferred_total_pages == 5
                    else (rng.randint(8, 16) if preferred_total_pages == 4 else rng.randint(5, 14))
                )
            )
        )
    )
    unit_rng = random.Random(seed ^ 0x554E4954)
    is_na_corridor = orig_cc in ("US", "CA") or dest_cc in ("US", "CA")
    temp_unit = (
        "fahrenheit"
        if (want_reefer and unit_rng.random() < (0.40 if is_na_corridor else 0.14))
        else "celsius"
    )
    containers, tare_by_id, vgm_dp = _build_containers(
        n_ctrs=n_ctrs,
        ctr_prefix=carrier["ctr_prefix"],
        is_reefer=want_reefer,
        temp_c=comm.get("temp_celsius") if want_reefer else None,
        rng=rng,
        temp_unit=temp_unit,
        cargo_state=cargo_state,
    )

    # Draw a commodity demand profile before packing whole units into the
    # actual equipment. Breakbulk binds gross mass & volume plausibly to unit count & density!
    cargo_rng = random.Random(seed ^ 0xCA7601)
    q_lo, q_hi = comm["typical_qty_range"]
    q_hi_eff = max(q_lo + 1, q_hi)
    u_kg = rng.uniform(*comm["unit_gross_kg_range"])
    u_cbm = rng.uniform(*comm["unit_cbm_range"])
    package_demands: list[int] = []
    loads: dict[str, Load] = {}
    placement_qty: dict[str, int] = {}
    if n_ctrs > 0:
        if n_ctrs == 1:
            package_demands = [max(1, cargo_rng.randint(q_lo, q_hi_eff))]
        elif cargo_rng.random() < 0.34:
            # Uniform per-container stowage (e.g. 990 bags/ctr x 10 ctrs = 9,900)
            q_per = max(1, cargo_rng.randint(q_lo, q_hi_eff))
            package_demands = [q_per for _ in range(n_ctrs)]
        else:
            # Independent varied per-container stowage (no mod-2 / mod-3 divisibility artifact!)
            q_base = max(2, cargo_rng.randint(q_lo, q_hi_eff))
            for _ in range(n_ctrs):
                jitter = max(1, round(q_base * cargo_rng.uniform(0.65, 1.35)))
                package_demands.append(jitter)
            # Break accidental uniform parity on 2-ctr or 3+-ctr batches cleanly
            if (
                n_ctrs >= 2
                and sum(package_demands) % min(n_ctrs, 3) == 0
                and cargo_rng.random() < 0.55
            ):
                package_demands[-1] += 1
        loads = draw_loads(
            containers,
            package_demands,
            unit_kg=u_kg,
            unit_m3=u_cbm,
            kg_range=comm["unit_gross_kg_range"],
            m3_range=comm["unit_cbm_range"],
            tare_by_id=tare_by_id,
        )
        placement_qty = {key: load.quantity for key, load in loads.items()}
        pkg_qty = sum(placement_qty.values())
        vol_dp = rng.choices([1, 2, 3], weights=[0.55, 0.25, 0.20], k=1)[0]
    else:
        pkg_qty = max(1, cargo_rng.randint(q_lo, q_hi_eff))
        # Guard against impossible 1-unit non-vehicle heavy breakbulk (e.g. 1 bicycle wheel rim @ 275t)
        is_true_heavy_bb = (
            (not c0_short_non_roro)
            and cargo_rng.random() < 0.62
            and (pkg_qty >= 2 or cargo_state in ("heavy_machinery", "dry_bulk"))
        )
        if want_dg:
            # Packaged non-containerized shipments have the same unit bounds.
            # An unrelated heavy-lift draw would change the mass per package.
            gw_raw_kg = pkg_qty * u_kg
            vol_dp = rng.choices([1, 2, 3], weights=[0.55, 0.25, 0.20], k=1)[0]
            vol_cbm = round(pkg_qty * u_cbm, vol_dp)
        elif is_true_heavy_bb:
            # Plausible heavy breakbulk / project cargo mass bound to unit count & realistic density
            # (0.35 - 4.2 t/m^3; max ~45t per heavy machine/coil unit!).
            max_unit_kg = 45000.0 if cargo_state == "heavy_machinery" else 22000.0
            min_bb_kg = min(32000.0, max(3500.0, pkg_qty * max_unit_kg * 0.25))
            max_bb_kg = min(380000.0, max(min_bb_kg + 1000.0, pkg_qty * max_unit_kg))
            gw_raw_kg = round(cargo_rng.uniform(min_bb_kg, max_bb_kg), 1)
            density_t_per_m3 = cargo_rng.uniform(0.35, 3.80)
            vol_dp = rng.choices([1, 2, 3], weights=[0.55, 0.25, 0.20], k=1)[0]
            vol_cbm = round(max(12.0, min(950.0, (gw_raw_kg / 1000.0) / density_t_per_m3)), vol_dp)
        else:
            gw_raw_kg = max(120.0, min(26000.0, pkg_qty * u_kg))
            vol_dp = rng.choices([1, 2, 3], weights=[0.55, 0.25, 0.20], k=1)[0]
            vol_cbm = round(max(1.2, min(65.0, pkg_qty * u_cbm)), vol_dp)
    use_mt = rng.random() < 0.06
    use_lb = (not use_mt) and (unit_rng.random() < (0.30 if is_na_corridor else 0.008))
    if use_mt:
        gross_unit = "metric_tonne"
        gw_dp = rng.choice([2, 3])
        net_fraction = rng.uniform(0.88, 0.96)
    elif use_lb:
        gross_unit = "pound"
        gw_dp = unit_rng.choices([0, 1, 2], weights=[0.35, 0.35, 0.30], k=1)[0]
        net_fraction = unit_rng.uniform(0.88, 0.96)
    else:
        gross_unit = "kilogram"
        gw_dp = rng.choices([0, 1, 2], weights=[0.65, 0.20, 0.15], k=1)[0]
        net_fraction = rng.uniform(0.88, 0.96)

    # Marks & Numbers (~36% substantive across 6 diverse maritime archetypes, ~15% verbatim no-marks,
    # ~49% None — NEVER fabricate N/M when unprinted; NEVER emit "MADE IN <COUNTRY>" unless goods.origin is set!)
    want_goods_origin = rng.random() < 0.24
    goods_origin_obj, goods_origin_kind = (
        _synth_goods_origin(orig_cc, orig_city_fallback, pol_name, rng)
        if want_goods_origin
        else ({}, "none")
    )
    can_origin_in_marks_or_desc = bool(
        want_goods_origin
        and goods_origin_kind == "standard_country"
        and str(goods_origin_obj.get("name") or "").isupper()
    )
    marks_rng = random.Random(rng.getrandbits(32))
    mk_roll = marks_rng.random()
    cng_w0 = consignee_co["name"].split()[0].upper()[:12].strip()
    city_u = consignee_co["city"].upper().strip()
    city_short = (city_u if len(city_u) <= 14 else city_u.split()[0][:14]).strip()
    orig_country_u = _COUNTRY_NAMES[orig_cc].upper()
    hs_chapters = {str(h)[:2] for h in (comm.get("hs_codes") or []) if str(h)}
    is_vehicle_or_machinery_hs = bool(hs_chapters & {"84", "87"})
    preserve_deterministic_marks = False
    batch_dates = False
    if mk_roll < 0.48:
        mk_style = marks_rng.choices(
            [
                "single_word",
                "brand_dest_range",
                "industrial_po_lot",
                "batch_dates",
                "chassis_serial",
                "multi_line_export",
                "as_per_ref",
                "label_like_stencil",
                "short_alnum_codes",
            ],
            weights=[
                0.20,
                0.22,
                0.08,
                0.04,
                0.26
                if (is_bb and (not c0_short_non_roro) and is_vehicle_or_machinery_hs)
                else (0.04 if is_vehicle_or_machinery_hs else 0.0),
                0.13,
                0.07,
                0.06,
                0.16,
            ],
            k=1,
        )[0]
        if mk_style == "short_alnum_codes":
            # Authentic compact single-token carton/batch/order stencil codes (e.g. Y6N003253, 10467701, LOT4402)
            preserve_deterministic_marks = True
            code_kind = marks_rng.choice(["carton_alnum", "order_digits", "lot_code"])
            n_codes = marks_rng.randint(1, 4)
            if code_kind == "carton_alnum":
                p3 = f"{marks_rng.choice('ABCDEFGHKLPQRSTUVWXYZ')}{marks_rng.randint(1, 9)}{marks_rng.choice('ABCDEFGHKLMNPQRSTUVWXYZ')}"
                cur_n = marks_rng.randint(100000, 999900)
                marks = []
                for k in range(n_codes):
                    if k > 0:
                        cur_n += marks_rng.randint(1, 7)
                    marks.append(f"{p3}{cur_n:06d}")
            elif code_kind == "order_digits":
                base_d = marks_rng.randint(10000000, 99999900)
                marks = [str(base_d + k) for k in range(n_codes)]
            else:
                pref_l = marks_rng.choice(["LOT", "PO-", "BALE", "CASE", "ITEM"])
                base_l = marks_rng.randint(1000, 99900)
                marks = [f"{pref_l}{base_l + k}" for k in range(n_codes)]
        elif mk_style == "single_word":
            marks = [
                marks_rng.choice(
                    [
                        cng_w0,
                        f"{city_short} FREE ZONE",
                        f"ORDER {marks_rng.randint(100000, 999999)}",
                        f"REF {marks_rng.randint(10000, 99999)}",
                        f"{cng_w0}-{city_short}"[:22].strip("- "),
                        "AS ADDRESSED",
                    ]
                )
            ]
        elif mk_style == "as_per_ref":
            marks = [
                marks_rng.choice(
                    [
                        "AS PER APPENDIX",
                        "AS PER INVOICE",
                        "AS PER ATTACHED PAGE(S)",
                        "AS PER PACKING LIST",
                        "AS PER ATTACHED LIST",
                        "AS ADDRESSED",
                    ]
                )
            ]
        elif mk_style == "label_like_stencil":
            # Authentic label-like mark tokens (e.g. COSCO ["PRODUCT NAME", "LOT NO. ..."] JSON crash fix!)
            lot_code = f"{marks_rng.choice('ABCDEFGH')}{marks_rng.randint(10000, 99999)}"
            marks = marks_rng.choice(
                [
                    [
                        "PRODUCT NAME",
                        f"LOT NO. {lot_code}",
                        f"CARTON NOS: 01 TO {max(10, min(pkg_qty, 3999))}",
                    ],
                    ["ITEM NAME", "BATCH NO.", f"CASE NO. 1-{max(10, min(pkg_qty, 999))}"],
                    [
                        "PRODUCT CODE",
                        f"LOT NO.: {lot_code}",
                        f"PALLET NO. 1-{max(2, min(pkg_qty, 99))}",
                    ],
                ]
            )
            if can_origin_in_marks_or_desc:
                marks.append(f"MADE IN {orig_country_u}")
        elif mk_style == "brand_dest_range":
            line2_pool = [
                f"{city_short} 1-{max(10, min(pkg_qty, 999))}",
                f"C/NO. 1-{max(10, min(pkg_qty, 999))}",
                f"CARTON NOS: 01 TO {max(10, min(pkg_qty, 3999))}",
                f"CASE NO.: {cng_w0}",
            ]
            if can_origin_in_marks_or_desc:
                line2_pool.append(f"MADE IN {orig_country_u}")
            marks = [cng_w0, marks_rng.choice(line2_pool)]
        elif mk_style == "industrial_po_lot":
            marks = list(comm.get("sample_marks") or [f"PO {marks_rng.randint(10000, 99999)}"])
            mark_hdr = city_short if city_short.startswith(cng_w0) else f"{cng_w0} {city_short}"
            marks.insert(0, mark_hdr[:22].strip())
        elif mk_style == "batch_dates":
            b_code = f"{marks_rng.choice('ABCDEFGH')}{marks_rng.randint(10000, 99999)}"
            batch_dates = True
            preserve_deterministic_marks = True
            marks = [f"BATCH NO: {b_code}"]
        elif mk_style == "chassis_serial":
            ser_v = "".join(
                marks_rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ0123456789") for _ in range(17)
            )
            marks = [
                f"{marks_rng.choice(['CHASSIS NO:', 'CHASSIS NOS :', 'VIN No.', 'SERIAL NO:', 'S/N:'])} {ser_v}"
            ]
        else:
            dest_line = f"{city_short}, {_COUNTRY_NAMES[dest_cc].upper()}"[:26].strip(", ")
            marks = [
                cng_w0,
                f"ITEM NO: {marks_rng.choice('ABCDEFGH')}-{marks_rng.randint(100, 9999)}",
                dest_line,
                f"MADE IN {orig_country_u}"
                if can_origin_in_marks_or_desc
                else f"C/NO. 1-{max(10, min(pkg_qty, 999))}",
            ]
        marks = [m.strip() for m in marks if m and m.strip()]
    elif mk_roll < 0.62:
        marks = [
            marks_rng.choices(
                ["N/M", "NO MARKS", "NO MARKS AND NUMBERS", "N.M.", "NA"],
                weights=[0.74, 0.13, 0.05, 0.04, 0.04],
                k=1,
            )[0]
        ]
    else:
        marks = None

    # Tightened §17.5 physical handling instructions (~17% overall for strong sparse-leaf learning at N=600,
    # with strict mutual exclusion so conflicting ventilation directives never co-occur!)
    handling_opts = list(comm.get("handling_options") or [])
    hi_prob = 0.42 if want_reefer else (0.38 if want_dg else 0.135)
    hi_rng = random.Random(rng.getrandbits(32))
    handling: list[str] = []
    if handling_opts and hi_rng.random() < hi_prob:
        k_hi = min(hi_rng.randint(1, 2), len(handling_opts))
        first_hi = hi_rng.choice(handling_opts)
        handling.append(first_hi)
        if k_hi == 2:
            first_is_vent = "VENT" in first_hi.upper()
            first_is_hum = ("HUMID" in first_hi.upper()) or ("RH" in first_hi.upper())
            compat = [
                opt
                for opt in handling_opts
                if opt != first_hi
                and not (first_is_vent and "VENT" in opt.upper())
                and not (first_is_hum and (("HUMID" in opt.upper()) or ("RH" in opt.upper())))
            ]
            if compat:
                handling.append(hi_rng.choice(compat))

    # Strictly §17.1-compliant 3-axis PackagesR35 builder (typeOfPackages ONLY when OTHER_PACKAGE_TYPE!;
    # supports packageQuantity=None on ~8.5% unquantified/bulk docs matching REAL-149's 8.7%!)
    def _clean_pkg_entry(
        qty_v: int | None,
        fam_v: str,
        mat_v: str | None = None,
        quals_v: list[str] | None = None,
        other_txt: str | None = None,
    ) -> dict[str, Any]:
        ent: dict[str, Any] = {"packageFamily": fam_v}
        if qty_v is not None:
            ent["packageQuantity"] = int(qty_v)
        if mat_v:
            ent["packageMaterial"] = mat_v
        q_clean = sorted(set(quals_v or []))
        if q_clean:
            ent["packageQualifiers"] = q_clean
        if fam_v == "OTHER_PACKAGE_TYPE":
            if not other_txt:
                raise ValueError("An open package family requires its exact source noun")
            ent["typeOfPackages"] = other_txt
        return ent

    # Calibrate packageMaterial (~10-12% for robust sparse-leaf learning at N=600) and packageQualifiers (~2.8%)
    # Substituting DG replaces the commercial description, so an obligation
    # from that previous wording cannot migrate onto the DG package.
    declared = None if want_dg else comm.get("declared_package")
    sample_optional = comm.get("sample_optional_modifiers", True)
    _raw_pkg_mat = comm.get("package_material") if sample_optional else None
    _mat_keep_p = (
        1.0
        if _raw_pkg_mat in ("GLASS", "COMPOSITE", "PLYWOOD", "FIBERBOARD", "ALUMINIUM")
        else 0.85
    )
    optional_mat = _raw_pkg_mat if (_raw_pkg_mat and rng.random() < _mat_keep_p) else None
    eff_pkg_mat = optional_mat
    _raw_pkg_quals = comm.get("package_qualifiers") if sample_optional else None
    _qual_keep_p = (
        1.0
        if (
            _raw_pkg_quals
            and any(q in ("SOLID_BULK", "LIQUID_BULK", "UNPACKED") for q in _raw_pkg_quals)
        )
        else 0.36
    )
    eff_pkg_quals = _raw_pkg_quals if (_raw_pkg_quals and rng.random() < _qual_keep_p) else None

    if declared is not None:
        eff_pkg_mat = declared.get("package_material", optional_mat)
        eff_pkg_quals = sorted(
            set(eff_pkg_quals or ()) | set(declared.get("package_qualifiers", ()))
        )

    pkg_surface_alias: str | None = None
    pkg_rows: list[dict[str, Any]] = []
    # Decoupled Cargo Facts -> Document Declaration:
    # Explicitly separates physical shipment counts from which levels/figures this B/L prints:
    #   - `rows_only`: shipment header prints ONLY unquantified package noun; container rows print q_c NOUN
    #   - `nested_different`: outer (e.g. PALLETS) + inner (e.g. CARTONS) BOTH quantified; placements bind to ONE level
    #   - `equal_unquantified_secondary`: outer quantified + inner unquantified; placements sum to outer
    #   - `total_only`: shipment total printed; container rows omit per-container counts
    #   - `neither`: unquantified shipment + unquantified placements
    #   - `equal`: single package row == sum(placements) (zero mixed-family sums, zero unprinted 1-ctr sums!)
    decl_rng = random.Random(seed ^ 0xDEC1A4E)
    cargo_qty_mode = "equal"
    alloc_pkg_index = 0
    omit_pkg_qty = False
    unquantified_secondary_pkg = False
    omit_gross_weight = decl_rng.random() < 0.042
    omit_pkg_family = False

    if declared is not None and "inner" in declared:
        # The phrase states an inner noun (e.g. bags on pallets), but neither
        # its count nor a packing ratio. Only the outer level owns the loads.
        inner_decl = declared["inner"]
        cargo_qty_mode = "equal_unquantified_secondary"
        unquantified_secondary_pkg = True
        pkg_rows = [
            _clean_pkg_entry(
                pkg_qty,
                comm["package_family"],
                eff_pkg_mat,
                eff_pkg_quals,
                comm.get("type_of_packages"),
            ),
            _clean_pkg_entry(
                None,
                inner_decl["package_family"],
                inner_decl.get("package_material"),
                inner_decl.get("package_qualifiers"),
                inner_decl.get("type_of_packages"),
            ),
        ]
    elif is_bb:
        omit_pkg_qty = (comm["package_family"] != "OTHER_PACKAGE_TYPE") and (
            decl_rng.random() < 0.12
        )
        cargo_qty_mode = "neither" if omit_pkg_qty else "equal"
        pkg_rows = [
            _clean_pkg_entry(
                None if omit_pkg_qty else pkg_qty,
                comm["package_family"],
                eff_pkg_mat,
                eff_pkg_quals,
                comm.get("type_of_packages"),
            )
        ]
    else:
        c_roll = decl_rng.random()
        can_non_other = comm["package_family"] != "OTHER_PACKAGE_TYPE"
        can_nest = (
            not want_reefer
            and can_non_other
            and comm["package_family"]
            not in {
                "BULK",
                "UNPACKAGED",
                "TANK",
                "FLEXITANK",
                "FLEXIBAG",
                "VEHICLE",
            }
            and max(placement_qty.values()) > 1
        )
        # If a quantified nested draw cannot be represented, keep its one
        # physical level quantified. Do not route it into an omission mode.
        quantified_draw = not want_reefer and can_non_other and c_roll < 0.205
        if len(containers) >= 2 and can_non_other and c_roll < 0.090:
            cargo_qty_mode = "rows_only"
            omit_pkg_qty = True
            pkg_rows = [
                _clean_pkg_entry(
                    None,
                    comm["package_family"],
                    eff_pkg_mat,
                    eff_pkg_quals,
                    comm.get("type_of_packages"),
                )
            ]
        elif can_nest and c_roll < 0.175:
            # True nested multi-level packaging (e.g. 20 PALLETS containing 400 CARTONS):
            # placements allocate strictly at ONE stated level (`alloc_pkg_index` in {0, 1}), NEVER outer+inner!
            cargo_qty_mode = "nested_different"
            outer_fam = (
                comm["package_family"]
                if comm["package_family"] in ("PALLET", "CRATE", "SKID", "BUNDLE", "CASE")
                else decl_rng.choice(["PALLET", "CRATE", "SKID"])
            )
            inner_fam = (
                comm["package_family"]
                if comm["package_family"] not in (outer_fam, "OTHER_PACKAGE_TYPE")
                else decl_rng.choice(
                    [f for f in ("CARTON", "BAG", "BOX", "DRUM", "ROLL", "REEL") if f != outer_fam]
                )
            )
            units_per_outer = decl_rng.choice([4, 6, 8, 10, 12, 16, 20, 24, 25, 30, 40])
            # Keep the sampled level, including its material, on its original ID.
            # An incomplete last outer package belongs to the same container.
            if comm["package_family"] == outer_fam:
                outer = placement_qty
                inner = {key: q * units_per_outer for key, q in outer.items()}
                pkg_rows = [
                    _clean_pkg_entry(sum(outer.values()), outer_fam, eff_pkg_mat, eff_pkg_quals),
                    _clean_pkg_entry(sum(inner.values()), inner_fam),
                ]
            else:
                inner = placement_qty
                outer = {
                    key: (q + units_per_outer - 1) // units_per_outer for key, q in inner.items()
                }
                pkg_rows = [
                    _clean_pkg_entry(sum(outer.values()), outer_fam),
                    _clean_pkg_entry(sum(inner.values()), inner_fam, eff_pkg_mat, eff_pkg_quals),
                ]
            alloc_pkg_index = 0 if decl_rng.random() < 0.55 else 1
            placement_qty = outer if alloc_pkg_index == 0 else inner
            pkg_qty = sum(placement_qty.values())
        elif can_nest and c_roll < 0.205:
            cargo_qty_mode = "equal_unquantified_secondary"
            unquantified_secondary_pkg = True
            # Secondary unquantified package must be a physically coherent unitizing/outer wrapper
            # (e.g., drums/cartons/bags on PALLETS or SKIDS — never drums paired with ROLLS!).
            if comm["package_family"] in ("PALLET", "SKID", "CRATE", "BUNDLE"):
                sec_pool = [f for f in ("CARTON", "BAG", "BOX", "DRUM") if f != comm["package_family"]]
            else:
                sec_pool = [f for f in ("PALLET", "SKID", "CRATE") if f != comm["package_family"]]
            fam2 = decl_rng.choice(sec_pool)
            pkg_rows = [
                _clean_pkg_entry(
                    pkg_qty,
                    comm["package_family"],
                    eff_pkg_mat,
                    eff_pkg_quals,
                    comm.get("type_of_packages"),
                ),
                _clean_pkg_entry(None, fam2),
            ]
        elif not quantified_draw and len(containers) >= 2 and c_roll < 0.228:
            cargo_qty_mode = "total_only"
            pkg_rows = [
                _clean_pkg_entry(
                    pkg_qty,
                    comm["package_family"],
                    eff_pkg_mat,
                    eff_pkg_quals,
                    comm.get("type_of_packages"),
                )
            ]
        elif not quantified_draw and can_non_other and c_roll < 0.240:
            cargo_qty_mode = "neither"
            omit_pkg_qty = True
            pkg_rows = [
                _clean_pkg_entry(
                    None,
                    comm["package_family"],
                    eff_pkg_mat,
                    eff_pkg_quals,
                    comm.get("type_of_packages"),
                )
            ]
        else:
            cargo_qty_mode = "equal"
            if (
                not quantified_draw
                and can_non_other
                and decl_rng.random() < 0.025
                and declared is None
            ):
                # Authentic bare numeric package count without packageFamily (matching Real Ext[67]!)
                omit_pkg_family = True
                pkg_rows = [{"packageQuantity": int(pkg_qty)}]
            else:
                pkg_rows = [
                    _clean_pkg_entry(
                        pkg_qty,
                        comm["package_family"],
                        eff_pkg_mat,
                        eff_pkg_quals,
                        comm.get("type_of_packages"),
                    )
                ]
        # §17.1 European commercial synonym surface aliases (COLLIES -> PACKAGE, SPOOLS -> REEL)
        if cargo_qty_mode == "equal" and not omit_pkg_family:
            if comm["package_family"] == "PACKAGE" and rng.random() < 0.05:
                pkg_surface_alias = rng.choice(["COLLIES", "COLLI"])
            elif comm["package_family"] == "REEL" and rng.random() < 0.25:
                pkg_surface_alias = "SPOOLS"

    omit_goods_desc = bool(
        (not want_dg) and (not want_reefer) and (not is_bb) and decl_rng.random() < 0.012
    )
    goods_item: dict[str, Any] = {
        "numberAndTypeOfPackages": pkg_rows,
    }
    if not omit_goods_desc:
        goods_item["description"] = goods_desc
    if containers:
        if cargo_qty_mode in ("neither", "total_only"):
            goods_item["splitGoodsPlacement"] = [
                {"equipmentIdentifier": c["equipmentIdentifier"]} for c in containers
            ]
        else:
            goods_item["splitGoodsPlacement"] = [
                {
                    "equipmentIdentifier": c["equipmentIdentifier"],
                    "packageQuantity": placement_qty[c["equipmentIdentifier"]],
                }
                for c in containers
            ]

    if rng.random() < 0.64:
        goods_item["hsCodes"] = [_extend_hs_code(h, rng) for h in comm["hs_codes"]]
    if want_goods_origin and goods_origin_obj:
        goods_item["origin"] = goods_origin_obj
    dual_kg_col_mt_body = bool((not omit_gross_weight) and use_mt and rng.random() < 0.45)
    show_net = not omit_gross_weight and (dual_kg_col_mt_body or rng.random() < 0.26)
    show_volume = rng.random() < 0.61
    # Allow per-container row weights on multi-container bills (including omitted aggregate gross!)
    # AND on ~62% of single-container bills (Real-149: 26/41, Real-600: 200/267 align ID+pkg+gross!).
    # Use an isolated side-channel RNG for singleton row association so the primary RNG stream
    # (and cached DeepSeek linguistic request hashes) remain 100% invariant across matched seeds!
    show_rows = len(containers) >= 2 and rng.random() < (0.78 if not omit_gross_weight else 0.55)
    singleton_show_rows = (
        len(containers) == 1
        and (not omit_gross_weight)
        and random.Random(seed ^ 0x51C5B007).random() < 0.62
    )
    per_ctr_measures: dict[str, dict[str, Any]] = {}
    if loads:
        # Keep hidden rounding independent of the display stream. Every shipment
        # total and VGM comes from the same keyed loads, even without printed rows.
        gross, weights = declare_measure(loads, gross_unit, gw_dp, rng if show_rows else cargo_rng)
        vol_cbm, volumes = declare_measure(
            loads, "cubic_metre", vol_dp, rng if show_rows and show_volume else cargo_rng
        )
        for ctr in containers:
            key = ctr["equipmentIdentifier"]
            if tare_by_id:
                ctr["verifiedGrossMass"] = {
                    "value": packed_mass_kg(weights[key], gross_unit, tare_by_id[key], vgm_dp[key]),
                    "unit": "kilogram",
                }
            if show_rows or singleton_show_rows:
                row = {"grossWeight": {"value": weights[key], "unit": gross_unit}}
                if show_volume:
                    row["volume"] = {"value": volumes[key], "unit": "cubic_metre"}
                per_ctr_measures[key] = row
    else:
        # Breakbulk is sampled at shipment level, without a container cap.
        kg_per_unit = 1000.0 if use_mt else (KG_PER_POUND if use_lb else 1.0)
        gross = round(gw_raw_kg / kg_per_unit, gw_dp)
    if not omit_gross_weight:
        goods_item["grossWeight"] = {"value": gross if gw_dp else int(gross), "unit": gross_unit}
    if show_net:
        net = round(gross * net_fraction, gw_dp)
        goods_item["netWeight"] = {"value": net if gw_dp else int(net), "unit": gross_unit}
    if show_volume:
        goods_item["volume"] = {"value": vol_cbm, "unit": "cubic_metre"}
    if handling:
        goods_item["handlingInstructions"] = handling
    if dg_list:
        goods_item["dangerousGoods"] = dg_list

    # 5. Dates, B/L IDs, transport, freight, serviceMode
    # v32 BUGFIX: Full multi-year calendar span (2022-2026) INCLUDING full December (0..364)!
    # Fixes Pass 5 finding where 2026-01-01 + randint(0, 330) produced 0% December dates & 100% 2026!
    base_year = rng.choices(
        [2022, 2023, 2024, 2025, 2026], weights=[0.06, 0.22, 0.34, 0.26, 0.12], k=1
    )[0]
    days_in_yr = (
        366 if (base_year % 4 == 0 and (base_year % 100 != 0 or base_year % 400 == 0)) else 365
    )
    base_date = dt.date(base_year, 1, 1) + dt.timedelta(days=rng.randint(0, days_in_yr - 1))
    # Retain equal and distinct date cells, with loading no later than issuance.
    sob_lag = (
        0
        if rng.random() < 0.50
        else rng.choices([4, 3, 2, 1], weights=[0.10, 0.16, 0.34, 0.40], k=1)[0]
    )
    sob_date_obj = base_date - dt.timedelta(days=sob_lag)
    inv_date_obj = min(sob_date_obj, base_date - dt.timedelta(days=rng.randint(3, 18)))
    if marks is not None:
        if batch_dates:
            # Keep the two-year shelf-life motif, with production in the preceding year.
            production = inv_date_obj - dt.timedelta(days=marks_rng.randrange(365))
            expiry = production + dt.timedelta(days=730)
            marks.append(f"PROD DATE: {production:%d/%m/%Y}")
            marks.append(
                f"MADE IN {orig_country_u}"
                if can_origin_in_marks_or_desc
                else f"EXP DATE: {expiry:%d/%m/%Y}"
            )
        goods_item["marksAndNumbers"] = marks
    bl_num = _synth_bl_number(carrier, pol_name, rng)
    # Match REAL-149 (~9.4% vessel-only B/Ls with omitted voyageNumber!)
    voy_num: str | None = None if rng.random() < 0.085 else _synth_voyage_number(rng)

    # Sample vessel from 16,356 public IMO/NOAA cargo vessels (92%) + phrase bank (8%)
    public_vessels = load_public_vessel_names()
    raw_vessel = (
        rng.choice(public_vessels)
        if (public_vessels and rng.random() < 0.92)
        else str(rng.choice(pb["vessels"]))
    )
    clean_vessel = _VESSEL_PREFIX_RE.sub("", raw_vessel).strip() or raw_vessel.strip()
    # v32 BUGFIX: Prepend synthetic carrier brand/SCAC prefix (~22% of major_liner vessels, e.g. `ACSL ANNA`)
    # in BOTH target & OCR so model never strips real carrier prefixes like `MSC ANNA -> ANNA`!
    if (
        carrier_tier == "major_liner"
        and (not unbranded_logo_only)
        and len(clean_vessel.split()) <= 2
        and rng.random() < 0.22
    ):
        c_brand_pref = carrier["scac"][:3] if rng.random() < 0.55 else carrier["scac"]
        if not clean_vessel.upper().startswith(c_brand_pref.upper()):
            clean_vessel = f"{c_brand_pref} {clean_vessel}"
    vessel_prefix = rng.choices(
        ["", "MV ", "M/V ", "M.V. "], weights=[0.58, 0.24, 0.12, 0.06], k=1
    )[0]
    separate_vessel_voyage_boxes = rng.random() < 0.48
    # Match REAL-149 (~3.4% 'V.XXXX' voyage numbers printed verbatim inside a dedicated voyage cell!)
    if voy_num is not None and separate_vessel_voyage_boxes and rng.random() < 0.07:
        voy_num = f"V.{voy_num}"
        voyage_prefix = ""
    else:
        voyage_prefix = rng.choices(["", "V. ", "VOY. "], weights=[0.94, 0.03, 0.03], k=1)[0]

    omit_bl_num = decl_rng.random() < 0.016
    omit_vessel = decl_rng.random() < 0.022
    omit_pod = decl_rng.random() < 0.016
    if omit_pod:
        route.pop("portOfDischarge", None)

    transport: dict[str, Any] = {}
    if not omit_vessel:
        transport["vesselName"] = clean_vessel
    if voy_num is not None and ((not omit_vessel) or decl_rng.random() < 0.40):
        transport["voyageNumber"] = voy_num
    if not unbranded_logo_only:
        transport["carrierName"] = carrier["name"]
        if rng.random() < 0.24:
            transport["carrierCode"] = carrier["scac"]
    if rng.random() < 0.125:
        imo6 = str(rng.randint(910000, 995999))
        transport["vesselImoNumber"] = f"{imo6}{compute_imo_check_digit(imo6)}"
    non_imo_vessel_ref_distractor = ""
    if not transport.get("vesselImoNumber") and rng.random() < 0.24:
        non_imo_vessel_ref_distractor = rng.choice(
            [
                f"VESSEL CODE: {rng.randint(100000, 999999):06d}",
                f"MANIFEST NO: {rng.randint(10000000, 99999999)}",
                f"CALL SIGN: {rng.choice(['9V', 'A7', 'VR', '3E', 'D5', 'H9'])}{rng.randint(1000, 9999)}",
                f"VOY REF: {rng.randint(100, 999)}",
            ]
        )

    # Calibrated strictly to REAL-149 serviceMode presence (~76% on containerized docs; on c=0 Ro-Ro/breakbulk,
    # ~70% omit serviceMode, ~14% handover-only PORT/PIER, ~10% LCL, and ONLY ~6% BREAKBULK matching Real 5%!)
    sm_roll = rng.random()
    service_mode: dict[str, Any] | None = None
    if is_bb:
        bb_sm_roll = random.Random(seed ^ 0xBB5E01).random()
        if bb_sm_roll < 0.06:
            service_mode = {
                "loadMode": "BREAKBULK",
                "originHandover": "PORT",
                "destinationHandover": "PORT",
            }
        elif bb_sm_roll < 0.16:
            service_mode = {
                "loadMode": "LESS_THAN_CONTAINER_LOAD",
                "originHandover": "CONTAINER_FREIGHT_STATION",
                "destinationHandover": "CONTAINER_FREIGHT_STATION",
            }
        elif bb_sm_roll < 0.30:
            service_mode = {"originHandover": "PORT", "destinationHandover": "PORT"}
    elif sm_roll >= 0.24:
        load_m = rng.choices(
            ["FULL_CONTAINER_LOAD", "LESS_THAN_CONTAINER_LOAD", "FCL_TO_LCL", "LCL_TO_FCL"],
            weights=[0.87, 0.09, 0.02, 0.02],
            k=1,
        )[0]
        o_hand = rng.choices(
            [
                "CONTAINER_YARD"
                if load_m in ("FULL_CONTAINER_LOAD", "FCL_TO_LCL")
                else "CONTAINER_FREIGHT_STATION",
                "FREE_IN",
                "DOOR",
                "CONTAINER_FREIGHT_STATION",
                "PORT",
                "PIER",
                "RAIL_RAMP",
            ],
            weights=[0.56, 0.24, 0.07, 0.05, 0.04, 0.02, 0.02],
            k=1,
        )[0]
        d_hand = rng.choices(
            [
                "CONTAINER_YARD"
                if load_m in ("FULL_CONTAINER_LOAD", "LCL_TO_FCL")
                else "CONTAINER_FREIGHT_STATION",
                "FREE_OUT",
                "DOOR",
                "CONTAINER_FREIGHT_STATION",
                "PORT",
                "PIER",
                "RAIL_RAMP",
            ],
            weights=[0.50, 0.30, 0.07, 0.05, 0.04, 0.02, 0.02],
            k=1,
        )[0]
        if sm_roll < 0.49:
            service_mode = {
                "loadMode": load_m,
                "originHandover": o_hand,
                "destinationHandover": d_hand,
            }
        elif sm_roll < 0.75:
            service_mode = {"loadMode": load_m}
        else:
            service_mode = {"originHandover": o_hand, "destinationHandover": d_hand}

    # Match REAL-149 freight (~92.5% present, ~7.5% null/charter-party, covering ALL 4 paymentArrangement enums!)
    # v30 BUGFIX: NEVER emit paymentPlace={"name": "ORIGIN"|"DESTINATION"} in target (policy omits generic keywords!);
    # v32 BUGFIX: Populate paymentPlace AFTER placeOfIssue below (matching REAL-149: ~55% == placeOfIssue,
    # ~18% independent inland/commercial city, ~20% POL, ~7% POD — killing the 100% POL/POD shortcut!).
    freight_obj: dict[str, Any] | None = None
    freight_payable_keyword_distractor = ""
    want_freight_payment_place = False
    frt_roll = rng.random()
    if frt_roll < 0.895:
        frt_arr = rng.choices(
            ["prepaid", "collect", "third_party", "payable_elsewhere"],
            weights=[0.66, 0.29, 0.02, 0.03],
            k=1,
        )[0]
        freight_obj = {"paymentArrangement": frt_arr}
        # Stronger empty-POR / filled-paymentPlace contrast (~42% when placeOfReceipt is omitted vs ~32% otherwise)
        pay_place_p = 0.42 if "placeOfReceipt" not in route else 0.32
        if rng.random() < pay_place_p:
            want_freight_payment_place = True
        elif frt_arr in ("prepaid", "collect") and rng.random() < 0.16:
            freight_payable_keyword_distractor = "ORIGIN" if frt_arr == "prepaid" else "DESTINATION"
    elif frt_roll < 0.930:
        # Authentic paymentPlace-only freight (no explicit prepaid/collect printed -> `$.freight: <START> -> paymentPlace`)
        freight_obj = {}
        want_freight_payment_place = True

    target: dict[str, Any] = {
        "documentType": doc_type,
        "negotiability": negotiability,
        "route": route,
        "parties": parties,
        "goodsItemDetails": [goods_item],
    }
    if not omit_bl_num:
        target["billOfLadingNumber"] = bl_num
    if transport:
        target["transport"] = transport
    if containers:
        target["containerInformation"] = containers
    if service_mode is not None:
        target["serviceMode"] = service_mode
    if freight_obj is not None:
        target["freight"] = freight_obj
    if rng.random() < 0.016:
        # Avoid leading `O` (`OBL`) which PP-OCRv6 frequently aliases to `0` (`0BL`) on scan/fax presets.
        orig_num = rng.randint(100000000, 999999999)
        orig_pref = ("RBL", "KBL", "NBL", "TBL", "SBL")[orig_num % 5]
        target["originalBillOfLadingNumber"] = f"{orig_pref}{orig_num}"
    if rng.random() < 0.54:
        # v33b: Authentic bookingNumber families incl. BOTH `scac_plus_digits` (`COSU`+`6382497230`,
        # `EGLV`+10d, `OOLU`+10d) AND `scac_plus_alnum` (`ONEY`+`BCNF17952300`, `YMLU`+`M240201221`)
        # plus explicit-box `exact_bl` (~11% of booking docs = ~6% overall) so the extractor cleanly
        # distinguishes Booking vs B/L regardless of left/right column order!
        exact_bl_w = (0.12 if carrier_tier == "major_liner" else 0.07) if not omit_bl_num else 0.0
        scac_tot_w = 0.38 - exact_bl_w
        bk_style = rng.choices(
            ["bk_pref", "alnum", "digits", "scac_plus_digits", "scac_plus_alnum", "exact_bl"],
            weights=[0.22, 0.20, 0.20, scac_tot_w * 0.52, scac_tot_w * 0.48, exact_bl_w],
            k=1,
        )[0]
        if bk_style == "exact_bl" and not omit_bl_num:
            target["bookingNumber"] = bl_num
        elif bk_style == "bk_pref":
            bk_p2 = _avoid_digit_adjacent_oi(carrier["scac"][:2])
            target["bookingNumber"] = f"BK{bk_p2}{rng.randint(1000000, 9999999)}"
        elif bk_style == "alnum":
            bk_p3 = _avoid_digit_adjacent_oi(carrier["scac"][:3])
            target["bookingNumber"] = f"{bk_p3}{rng.randint(10000000, 99999999)}"
        elif bk_style == "digits":
            target["bookingNumber"] = str(rng.randint(100000000, 9999999999))
        elif bk_style == "scac_plus_digits" and not omit_bl_num:
            # COSCO / OOCL / Evergreen pattern: B/L = SCAC + 10 digits, Booking = bare 10-digit stem
            bk_core = str(rng.randint(1000000000, 9999999999))
            sc_clean = str(carrier["scac"]).upper().translate(str.maketrans({"O": "X", "I": "K"}))
            bl_num = f"{_avoid_digit_adjacent_oi(sc_clean)}{bk_core}"
            target["billOfLadingNumber"] = bl_num
            target["bookingNumber"] = bk_core
        elif not omit_bl_num:
            # ONE / Yang Ming / CMA pattern: B/L = SCAC + alnum stem (e.g. `BCNF17952300` or `M240201221`)
            if rng.random() < 0.50:
                bk_pref4 = _avoid_digit_adjacent_oi(
                    "".join(rng.choices("ABCDEFGHKMNPQRSTVWXZ", k=4))
                )
                bk_core = f"{bk_pref4}{rng.randint(10000000, 99999999)}"
            else:
                bk_core = f"{rng.choice('ABCDEFGHKMNRSTV')}{rng.randint(22, 26)}{rng.randint(1000000, 9999999)}"
            sc_clean = str(carrier["scac"]).upper().translate(str.maketrans({"O": "X", "I": "K"}))
            bl_num = f"{_avoid_digit_adjacent_oi(sc_clean)}{bk_core}"
            target["billOfLadingNumber"] = bl_num
            target["bookingNumber"] = bk_core
        else:
            target["bookingNumber"] = str(rng.randint(100000000, 9999999999))
        # Upgrade ~26% of distinct bookings to common real carrier `4L+8D` shape via isolated RNG
        # (preserving exact primary RNG stream and linguistic cache keys!).
        if bk_style in ("bk_pref", "alnum", "digits"):
            bk_v5_rng = random.Random(seed ^ 0x4B8D51C5)
            if bk_v5_rng.random() < 0.26:
                bk_p4 = _avoid_digit_adjacent_oi(
                    "".join(bk_v5_rng.choices("ABCDEFGHKMNPQRSTVWXZ", k=4))
                )
                target["bookingNumber"] = f"{bk_p4}{bk_v5_rng.randint(10000000, 99999999)}"
    if (doc_type == "HOUSE_BILL_OF_LADING" and rng.random() < 0.45) or (
        carrier_tier in ("forwarder_hbl", "nvocc")
        and doc_type in ("BILL_OF_LADING", "MULTIMODAL_TRANSPORT_DOCUMENT")
        and rng.random() < 0.045
    ):
        mbl_pref = rng.choice(["MBL", _avoid_digit_adjacent_oi(carrier["scac"])])
        cand_mbl = f"{mbl_pref}{rng.randint(100000000, 999999999)}"
        if cand_mbl != bl_num:
            target["masterBillOfLadingNumber"] = cand_mbl
    # Calibrated date regime matching REAL-149 (both=68%, iss_only=22%, sob_only=4%, both_null/draft=6%)
    date_regime = rng.choices(
        ["both", "iss_only", "sob_only", "both_null"],
        weights=[0.68, 0.22, 0.04, 0.06],
        k=1,
    )[0]
    if date_regime in ("both", "iss_only"):
        target["issueDate"] = base_date.isoformat()
    if date_regime in ("both", "sob_only"):
        target["shippedOnBoardDate"] = sob_date_obj.isoformat()
    if rng.random() < 0.91:
        # Match Real-Train-600 empirical 64.2% placeOfIssue != portOfLoading & REAL-149 22% Title Case!
        poi_roll = rng.random()
        if poi_roll < 0.56:
            orig_cities = cities_by_cc.get(orig_cc) or []
            alt_cities = [c for c in orig_cities[:15] if c.upper() != pol_name.upper()]
            if not alt_cities:
                alt_cities = [c for c in orig_cities if c.upper() != pol_name.upper()]
            if alt_cities:
                poi_name = rng.choice(alt_cities)
            elif shipper_co["city"].upper() != pol_name.upper():
                poi_name = shipper_co["city"]
            else:
                poi_name = pol_name
            poi_entry = _loc_entry(poi_name, orig_cc, country_prob=0.24)
        elif poi_roll < 0.64 and carrier.get("hq_city"):
            hq_nm = str(carrier["hq_city"]).strip().upper()
            hq_cty = str(carrier.get("hq_country") or "").strip().upper()
            poi_entry = {"name": hq_nm}
            if hq_cty and hq_cty.lower() not in hq_nm.lower() and rng.random() < 0.24:
                poi_entry["country"] = hq_cty
        else:
            poi_entry = _loc_entry(pol_name, orig_cc, country_prob=0.24)
        if rng.random() < 0.24:
            poi_entry["name"] = poi_entry["name"].title()
        target["placeOfIssue"] = poi_entry
    if freight_obj is not None and want_freight_payment_place:
        # v32: Break 100% POL/POD shortcut! Match REAL-149 (~55% == placeOfIssue, ~18% inland city, ~20% POL, ~7% POD)
        fp_roll = rng.random()
        poi_t = target.get("placeOfIssue")
        if fp_roll < 0.55 and isinstance(poi_t, dict) and poi_t.get("name"):
            freight_obj["paymentPlace"] = dict(poi_t)
        elif fp_roll < 0.73:
            side_cc = orig_cc if freight_obj.get("paymentArrangement") == "prepaid" else dest_cc
            inland_pool = [
                c
                for c in (cities_by_cc.get(side_cc) or [])[:20]
                if c.upper() not in (pol_name.upper(), pod_name.upper())
            ]
            fp_nm = (
                rng.choice(inland_pool)
                if inland_pool
                else (pol_name if side_cc == orig_cc else pod_name)
            )
            freight_obj["paymentPlace"] = _loc_entry(fp_nm, side_cc, country_prob=0.25)
        elif fp_roll < 0.93:
            freight_obj["paymentPlace"] = _loc_entry(pol_name, orig_cc, country_prob=0.25)
        else:
            freight_obj["paymentPlace"] = _loc_entry(pod_name, dest_cc, country_prob=0.25)
    if num_orig is not None:
        target["numberOfOriginals"] = num_orig

    # Authentic real-B/L surface date formats matching Real-Train-600!
    date_format = rng.choices(
        [
            "dd_mmm_yyyy",
            "iso",
            "dd_space_mmm_yyyy",
            "dd_slash_mm_yyyy",
            "dd_month_yyyy",
            "month_dd_yyyy",
            "dd_dot_mm_yyyy",
            "yyyy_slash_mm_dd",
            "mmm_dd_yyyy",
            "mmm_dot_dd_dot_yyyy",
            "dd_hyphen_month_yyyy",
        ],
        weights=[0.26, 0.21, 0.11, 0.10, 0.06, 0.05, 0.05, 0.04, 0.04, 0.04, 0.04],
        k=1,
    )[0]

    # Rendering options (varied across docs so model never learns single-convention shortcuts!)
    caption_casing = rng.choices(["title", "upper", "mixed_inst"], weights=[0.55, 0.30, 0.15], k=1)[
        0
    ]
    # Realistic 19-digit Egypt ACID (<9-digit consignee TAX ID> + YYYYMM + 4d):
    # On ~30% of Egypt ACID docs where consignee has a single 9-digit TIN, render the 19-digit ACID
    # as the sole carrier of that 9-digit TIN (acid_prefix_tin_mode='acid_only') so the model learns
    # Val-60 / Ext-89's #1 NAFEZA PID extraction rule without over-emitting 19-digit ACID itself!
    cng_tax9 = ""
    # Bug B1/B2 fix: Anchor ACID prefix to the actual Egyptian Importer (consignee, OR notifyParties[0]
    # when consignee is bare TO ORDER / Bank!), and NEVER hide a consignee TIN solely inside the ACID string
    # (`acid_prefix_tin_only = False`, matching 0/138 = 0.0% real Val-60 + Val-Ext-89 docs!).
    importer_pid_src = (
        notify_parties[0]
        if (
            (bare_to_order_consignee or bank_consignee)
            and notify_parties
            and isinstance(notify_parties[0], dict)
        )
        else consignee_obj
    )
    if isinstance(importer_pid_src, dict):
        for _pid in list(importer_pid_src.get("partyIdentifiers") or []):
            _digits_only = re.sub(r"[^0-9]", "", str(_pid.get("value") or ""))
            if len(_digits_only) == 9 and _pid.get("identifierType") in (
                "TAX_IDENTIFICATION_NUMBER",
                "VALUE_ADDED_TAX_NUMBER",
            ):
                cng_tax9 = _digits_only
                break
    want_acid = (corridor == "egypt_acid" and rng.random() < 0.90) or (
        dest_cc == "EG" and rng.random() < 0.90
    )
    acid_prefix9 = cng_tax9 if cng_tax9 else f"{rng.randint(100000000, 999999999)}"
    acid_distractor = (
        f"{acid_prefix9}{base_date.strftime('%Y%m')}{rng.randint(1000, 9999)}" if want_acid else ""
    )
    acid_prefix_tin_only = False
    # Explicit non-PID customs/commercial reference distractors (~24% of docs) so the extractor NEVER
    # confuses Import Permit #, AES ITN #, Customer PO, FMC Bond, or Shipping Bill # with partyIdentifiers!
    non_pid_ref_rng = random.Random(seed ^ 0x4E504944)
    non_pid_reference_distractors: list[str] = []
    if non_pid_ref_rng.random() < 0.24:
        ref_pool = [
            f"IMPORT PERMIT NO: IP-{base_date.year}-{non_pid_ref_rng.randint(10000, 99999)}",
            f"AES ITN: X{base_date.strftime('%Y%m%d')}{non_pid_ref_rng.randint(100000, 999999)}",
            f"CUSTOMER PO: PO-{non_pid_ref_rng.randint(100000, 999999)}",
            f"FMC BOND NO: {non_pid_ref_rng.randint(10000, 99999):06d}",
            f"S.B. NO: {non_pid_ref_rng.randint(1000000, 9999999)} DT.{inv_date_obj.strftime('%d.%m.%Y')}",
            f"EXPORT PERMIT #: EP-{non_pid_ref_rng.randint(100000, 999999)}",
        ]
        non_pid_reference_distractors = non_pid_ref_rng.sample(
            ref_pool, k=non_pid_ref_rng.choice([1, 2])
        )
    # Explicit non-handling commercial demurrage/free-time distractors (~15% of docs) so free-day clauses
    # are NEVER extracted into goods.handlingInstructions!
    demurrage_free_time_distractor = (
        non_pid_ref_rng.choice(
            [
                f"DM FREE DAY {non_pid_ref_rng.choice([14, 21, 28])} DAYS AT DESTINATION",
                f"{non_pid_ref_rng.choice([14, 21])} DAYS FREE DEMURRAGE AT POD",
                f"{non_pid_ref_rng.choice([14, 21])} DAYS COMBINED DEMURRAGE & DETENTION FREE TIME",
                "FREE TIME AT DESTINATION PORT: 14 CALENDAR DAYS",
            ]
        )
        if (not is_bb and non_pid_ref_rng.random() < 0.15)
        else ""
    )
    # Procedural raw-backslash address/mark injection (~2.5% matching REAL-149 2.7%!) for JSON `\\` escaping
    if non_pid_ref_rng.random() < 0.025:
        _bs_role = non_pid_ref_rng.choice(["shipper", "consignee"])
        _bs_p = parties.get(_bs_role)
        if isinstance(_bs_p, dict) and isinstance(_bs_p.get("addressLine"), str):
            _ad_s = _bs_p["addressLine"]
            if "/" in _ad_s:
                _bs_p["addressLine"] = _ad_s.replace("/", "\\", 1)
            elif ", " in _ad_s:
                _bs_p["addressLine"] = (
                    f"PLOT {non_pid_ref_rng.randint(1, 99)}\\{non_pid_ref_rng.choice('ABCDEF')} "
                    + _ad_s
                )
    vin_chars = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789"
    # Strictly gate CHASSIS / VIN NO distractors to vehicle/machinery HS chapters (84/87)!
    vin_distractor = (
        "".join(rng.choice(vin_chars) for _ in range(17))
        if (is_vehicle_or_machinery_hs and rng.random() < (0.72 if is_bb else 0.35))
        else ""
    )
    # Authentic non-target Carrier Local Office / Origin Issuing Branch / Booking Desk distractors
    # v32 BUGFIX: Calibrated strictly to REAL-149's 15.5% upper-right rate (was 48% -> crushed DA recall to 24%!)
    carrier_office_distractor_cap = ""
    carrier_office_distractor_lines: list[str] = []
    if (
        "deliveryAgent" not in parties
        and (not unbranded_logo_only)
        and carrier_placement_style != "signature_only"
        and rng.random() < 0.14
    ):
        carrier_office_distractor_cap, carrier_office_distractor_lines = (
            sample_carrier_local_office_distractor(carrier, pol_name, orig_cc, rng)
        )
    delivery_agent_is_carrier_subsidiary = bool(
        "deliveryAgent" in parties and (not unbranded_logo_only) and rng.random() < 0.28
    )
    # Realistic non-target SWIFT/BIC banking distractors (~4% of consignee/notify blocks)
    swift_bic_distractors: dict[str, str] = {}
    _bic_letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    if isinstance(consignee_obj, dict) and (not bank_consignee) and rng.random() < 0.04:
        b4 = "".join(rng.choice(_bic_letters) for _ in range(4))
        swift_bic_distractors["consignee"] = (
            f"{b4}{dest_cc.upper()}{rng.choice(['2A', 'DX', 'CA', 'XX'])}{rng.choice(['', 'XXX'])}"
        )
    if (
        notify_parties
        and isinstance(notify_parties[0], dict)
        and not notify_parties[0].get("sameAs")
        and rng.random() < 0.03
    ):
        b4 = "".join(rng.choice(_bic_letters) for _ in range(4))
        swift_bic_distractors["notify"] = (
            f"{b4}{dest_cc.upper()}{rng.choice(['2X', 'AD', 'AL', 'XX'])}"
        )
    # Authentic non-date/non-UN year distractors (~8%, e.g. CONTRACT NO. 2024/8841, INCOTERMS 2020)
    negative_year_distractor = (
        rng.choice(
            [
                f"CONTRACT NO. {rng.choice(['2024', '2025'])}/{rng.randint(1000, 9999)}",
                f"SALES ORDER REF: PO-{rng.choice(['2024', '2025'])}-{rng.randint(1000, 9999)}",
                f"INCOTERMS {rng.choice(['2020', '2010'])} CIF",
                f"ISO 9001:{rng.choice(['2015', '2024'])} CERTIFIED",
            ]
        )
        if rng.random() < 0.08
        else ""
    )
    # Calibrated to Real Val+Ext (52/149 = 34.9% FOREIGN EXPORTER COUNTRY on Egypt bills, down from 85%!)
    want_exporter_country_meta = (corridor == "egypt_acid" and rng.random() < 0.38) or (
        corridor != "egypt_acid" and rng.random() < 0.14
    )
    if want_exporter_country_meta:
        # Always bind printed EXPORTER COUNTRY / COUNTRY CODE to the actual shipper's country
        # (including cross-border trading-hub shippers) so documents never contradict shipper.country.
        exp_meta_cc = shipper_cc
        exporter_country_distractor = _COUNTRY_NAMES[exp_meta_cc].upper()
        exporter_country_code_distractor = exp_meta_cc.upper()
    else:
        exporter_country_distractor = ""
        exporter_country_code_distractor = ""
    # Calibrated to REAL-749 DA position spread including mid-right band (0.33<=y<0.67)
    delivery_agent_placement = rng.choices(
        ["upper", "footer", "mid_cargo"], weights=[0.42, 0.24, 0.34], k=1
    )[0]
    carrier_code_style = rng.choices(
        ["scac_colon", "scac_space", "carrier_code_colon", "dedicated_box"],
        weights=[0.35, 0.20, 0.25, 0.20],
        k=1,
    )[0]
    marks_mode = "substantive" if mk_roll < 0.48 else ("verbatim_nm" if mk_roll < 0.62 else "none")
    sm_placement = rng.choices(["cargo", "upper", "footer"], weights=[0.70, 0.18, 0.12], k=1)[0]
    # v30/v31b calibrated goods.origin placement matching REAL-149 (restrict marks/desc_inline to standard_country!)
    if want_goods_origin:
        if not can_origin_in_marks_or_desc:
            origin_placement = rng.choices(
                ["upper_box", "cargo_line"],
                weights=[0.46, 0.54],
                k=1,
            )[0]
        elif marks_mode == "substantive":
            origin_placement = rng.choices(
                ["marks", "desc_inline", "upper_box", "cargo_line"],
                weights=[0.50, 0.14, 0.18, 0.18],
                k=1,
            )[0]
        else:
            origin_placement = rng.choices(
                ["desc_inline", "upper_box", "cargo_line"],
                weights=[0.24, 0.38, 0.38],
                k=1,
            )[0]
    else:
        origin_placement = "cargo_line"
    sob_only_in_cargo = bool(target.get("shippedOnBoardDate") and rng.random() < 0.38)
    inv_date_distractor = (
        f"INV NO. {rng.choice(['EX', 'CI', 'PI'])}-{rng.randint(1000, 9999)} DT. {inv_date_obj.strftime('%d/%m/%Y')}"
        if rng.random() < 0.16
        else ""
    )
    # v30 REAL-749 rendering & multi-container anti-shortcut flags
    cross_line_generic_pkg_header = rng.random() < 0.14
    keep_3_5_ctrs_on_p0 = bool((3 <= len(containers) <= 5) and rng.random() < 0.22)
    per_ctr_p0_rider_total_mode = bool(
        len(containers) >= 2
        and per_ctr_measures
        and page_bucket != "1_page"
        and (not keep_3_5_ctrs_on_p0)
        and (not omit_pkg_qty)
        and rng.random() < 0.38
    )
    total_pkg_in_words_mode = bool(
        len(containers) >= 2 and (not omit_pkg_qty) and rng.random() < 0.09
    )
    desc_glued_prefix_mode = (
        rng.choices(["pkg_of", "ctr_stc_pkg", "pkg_with"], weights=[0.40, 0.35, 0.25], k=1)[0]
        if ((not cross_line_generic_pkg_header) and (not omit_pkg_qty) and rng.random() < 0.105)
        else ""
    )
    desc_glued_suffix_mode = (
        "origin_inline"
        if (want_goods_origin and origin_placement == "cargo_line" and rng.random() < 0.14)
        else ("hs_inline" if (goods_item.get("hsCodes") and rng.random() < 0.065) else "")
    )
    desc_repeat_mode = ""
    if len(containers) >= 2 and rng.random() < 0.18:
        desc_repeat_mode = "per_ctr_rows"
    elif page_bucket != "1_page" and rng.random() < 0.085:
        desc_repeat_mode = "on_rider"
    # v35 cargo/container manifest fidelity modes (calibrated directly to Real-749 & Val-Ext-89):
    # - desc_on_rider_only (~14% of multi-page docs -> ~9% overall, matching Real 8.5-16.9%)
    # - desc_split_p0_rider (~12% of multi-page docs -> splits multi-line descriptions across P0 -> P1)
    # - repeat_hs_per_ctr (78% repeating HS code per container + 22% single shared HS -> ~5-8% hs_rep)
    # - same_page_ctr_repeat (~5.5% intentional repeat -> ~2-3% net after exclusions, replacing 22.4% bug)
    # - cross_page_ctr_repeat (~14% of multi-page containerized docs -> ~5% overall, matching Real 1.7-5.2%)
    # - bottom_alloc_strip (~24% of 1-5 ctr docs -> ~8.5-12% net crisp single-line allocation strip at bottom of P0)
    # - zero_cbm_placeholder (~5.5% when volume is None -> ~2% overall, teaches 0.000 CBM != volume:0)
    # - soc_container_tag (~2.5% of containerized docs -> SHIPPER OWNED / SOC container tag)
    # - ctr_count_in_pkgs_col (~14% of single-pkg containerized docs -> "1 CTNR" above cargo pkgs)
    desc_on_rider_only = bool(page_bucket != "1_page" and rng.random() < 0.14)
    desc_split_p0_rider = bool(
        page_bucket != "1_page"
        and (not desc_on_rider_only)
        and desc_repeat_mode != "per_ctr_rows"
        and rng.random() < 0.12
    )
    repeat_hs_per_ctr = bool(
        goods_item.get("hsCodes") and desc_repeat_mode == "per_ctr_rows" and rng.random() < 0.78
    )
    same_page_ctr_repeat = bool(containers and len(containers) <= 4 and rng.random() < 0.055)
    cross_page_ctr_repeat = bool(
        containers
        and page_bucket != "1_page"
        and (not per_ctr_p0_rider_total_mode)
        and rng.random() < 0.14
    )
    bottom_alloc_strip = bool(
        containers
        and 1 <= len(containers) <= 5
        and (not per_ctr_p0_rider_total_mode)
        and rng.random() < 0.24
    )
    zero_cbm_placeholder = bool((not goods_item.get("volume")) and rng.random() < 0.055)
    soc_container_tag = bool(containers and rng.random() < 0.025)
    ctr_count_in_pkgs_col = bool(
        containers
        and len(pkg_rows) == 1
        and pkg_rows[0].get("packageQuantity") is not None
        and (not per_ctr_p0_rider_total_mode)
        and (not cross_line_generic_pkg_header)
        and rng.random() < 0.14
    )
    # Calibrated role-specific same-region name/address boundary sharing (matching Real 21/487 = 4.3%,
    # heaviest on deliveryAgent 11/21, consignee 5/21, notify 5/21; fixes v32's 0.005 overcorrection!).
    v30_party_roles = ("shipper", "consignee", "notify", "forwardingAgent", "deliveryAgent")
    _glued_na_probs = {
        "shipper": 0.030,
        "consignee": 0.055,
        "notify": 0.055,
        "forwardingAgent": 0.040,
        "deliveryAgent": 0.095,
    }
    party_glued_name_addr = {r_k: (rng.random() < _glued_na_probs[r_k]) for r_k in v30_party_roles}
    party_glued_addr_contact = {r_k: (rng.random() < 0.18) for r_k in v30_party_roles}
    party_disjoint_interrupted = {
        r_k: ((not party_glued_name_addr[r_k]) and rng.random() < 0.048) for r_k in v30_party_roles
    }
    hs_surface_style = rng.choices(
        ["plain", "dotted", "spaced", "slashed"], weights=[0.50, 0.26, 0.16, 0.08], k=1
    )[0]
    voy_hdr_roll = rng.random()
    voy_top_left = bool(voy_num is not None and voy_hdr_roll < 0.14)
    voy_top_right = bool(voy_num is not None and 0.14 <= voy_hdr_roll < 0.28)
    # v33 COSCO/Yang Ming SCAC-prefix preservation contrast: when B/L is SCAC+digits (and distinct from
    # bookingNumber), print the bare numeric stem as a secondary REF line so extractor NEVER drops the 4-letter SCAC!
    bl_bare_numeric_ref = ""
    if (
        (not omit_bl_num)
        and re.fullmatch(r"[A-Z]{4}\d{7,10}", bl_num)
        and bl_num[4:] != str(target.get("bookingNumber") or "")
        and rng.random() < 0.34
    ):
        bl_bare_numeric_ref = bl_num[4:]

    # Decoupled per-mention party ID placement: breaks the 100% co-location shortcut on multi-ID roles!
    base_pid_placement = rng.choices(
        ["PARTY_BOX", "CARGO_BODY", "BOTH"], weights=[0.20, 0.44, 0.36], k=1
    )[0]
    pid_place_rng = random.Random(seed ^ 0x1D591AC)
    party_id_mentions: dict[str, list[str]] = {}
    has_rider_pg = page_bucket != "1_page"
    for role_m in ("shipper", "consignee", "notifyParties", "forwardingAgent", "deliveryAgent"):
        p_m = (
            (parties.get("notifyParties") or [None])[0]
            if role_m == "notifyParties"
            else parties.get(role_m)
        )
        pids_m = list(p_m.get("partyIdentifiers") or []) if isinstance(p_m, dict) else []
        if not pids_m:
            continue
        if role_m == "deliveryAgent":
            party_id_mentions[role_m] = ["PARTY_BOX" for _ in pids_m]
        elif (
            role_m == "notifyParties"
            and (bank_consignee or bare_to_order_consignee)
            and pid_place_rng.random()
            < (0.85 if (bank_consignee and (dest_cc == "EG" or corridor == "egypt_acid")) else 0.68)
        ):
            # Bank/TO-ORDER L/C bills: print Importer Tax/VAT/TRN ID strictly in CARGO_BODY (NOT inside Notify box!)
            # so model learns Bank consignee + cargo-body "IMPORTER TAX ID" -> notifyParties[0] (`bank_notify_ownership`)!
            party_id_mentions[role_m] = ["CARGO_BODY" for _ in pids_m]
        elif len(pids_m) == 1:
            party_id_mentions[role_m] = [base_pid_placement]
        else:
            # Multi-ID role: keep placement strictly monotonic in document reading order
            # (PARTY_BOX -> CARGO_BODY -> RIDER_PAGE) so supervised partyIdentifiers[] order always
            # agrees with printed OCR reading order (zero out-of-order inversions).
            sp_roll = pid_place_rng.random()
            if sp_roll < 0.54:
                second_loc = (
                    "RIDER_PAGE"
                    if (has_rider_pg and pid_place_rng.random() < 0.38)
                    else "CARGO_BODY"
                )
                locs_m = ["PARTY_BOX"] + [second_loc for _ in range(len(pids_m) - 1)]
                if len(pids_m) >= 3 and has_rider_pg and pid_place_rng.random() < 0.50:
                    locs_m[1] = "CARGO_BODY"
                    locs_m[2] = "RIDER_PAGE"
                party_id_mentions[role_m] = locs_m
            elif sp_roll < 0.74:
                party_id_mentions[role_m] = ["BOTH"] + [
                    "CARGO_BODY" for _ in range(len(pids_m) - 1)
                ]
            else:
                party_id_mentions[role_m] = [base_pid_placement for _ in pids_m]

    # Negative ISO-6346 distractor on c0 bills (`candidate_vs_distractor` 0/8 causal fix!):
    # ~28% of zero-container bills carry an ISO-6346-shaped code strictly inside a non-equipment
    # booking/prior-ref/file-ref field that MUST NOT be extracted into containerInformation!
    c0_iso_ref_distractor = ""
    if not containers:
        c0_dist_rng = random.Random(seed ^ 0xC0D157)
        if c0_dist_rng.random() < 0.28:
            d_owner = "".join(c0_dist_rng.choices("ABCDEFGHKMNPRSTVWXZ", k=3)) + c0_dist_rng.choice(
                "UJZ"
            )
            d_ser = f"{c0_dist_rng.randint(100000, 999999):06d}"
            d_chk = compute_iso6346_check_digit(d_owner, d_ser)
            c0_iso_ref_distractor = f"{d_owner}{d_ser}{d_chk}"

    render_options = {
        "bl_bare_numeric_ref": bl_bare_numeric_ref,
        "c0_iso_ref_distractor": c0_iso_ref_distractor,
        "party_id_placement": base_pid_placement,
        "party_id_mentions": party_id_mentions,
        "cargo_qty_mode": cargo_qty_mode,
        "alloc_pkg_index": alloc_pkg_index,
        "c0_short_non_roro": c0_short_non_roro,
        "interleave_seal_subrow": bool(2 <= len(containers) <= 6 and rng.random() < 0.40),
        "unbranded_logo_only": unbranded_logo_only,
        "carrier_in_signature_only": carrier_in_signature_only,
        "carrier_placement_style": carrier_placement_style,
        "carrier_code_style": carrier_code_style,
        "non_imo_vessel_ref_distractor": non_imo_vessel_ref_distractor,
        "exporter_country_distractor": exporter_country_distractor,
        "exporter_country_code_distractor": exporter_country_code_distractor,
        "package_surface_alias": pkg_surface_alias,
        "unquantified_secondary_pkg": unquantified_secondary_pkg,
        "freight_payable_keyword_distractor": freight_payable_keyword_distractor,
        # Continuation-page (page >= 1) spillover calibrated to Real-Train-600!
        "hs_on_rider": rng.random() < 0.15,
        "net_wt_on_rider": rng.random() < 0.18,
        "handling_on_rider": rng.random() < 0.30,
        "party_id_on_rider": rng.random() < 0.22,
        "delivery_agent_on_rider": rng.random() < 0.13,
        "marks_on_rider": bool(marks and rng.random() < 0.18),
        "marks_in_desc_col": bool(marks and rng.random() < 0.10),
        "voyage_in_top_left_header": voy_top_left,
        "voyage_in_top_right_header": voy_top_right,
        "notify2_in_upper": bool(len(notify_parties) >= 2 and rng.random() < 0.58),
        "transshipment_dedicated_cell": bool(
            route.get("transshipmentPort") and rng.random() < 0.58
        ),
        "dual_kg_col_mt_body": dual_kg_col_mt_body,
        "carrier_office_distractor_cap": carrier_office_distractor_cap,
        "carrier_office_distractor_lines": carrier_office_distractor_lines,
        "swift_bic_distractors": swift_bic_distractors,
        "negative_year_distractor": negative_year_distractor,
        # v32: Match REAL-149 container line format (STANDALONE_END ~55%, AFTER=SIZE_TYPE ~18%!)
        "interleave_ctr_in_marks_col": rng.random() < 0.34,
        "cross_line_generic_pkg_header": bool(
            cross_line_generic_pkg_header and cargo_qty_mode == "equal" and not omit_pkg_family
        ),
        "include_negative_legal_clauses": (False if c0_short_non_roro else (rng.random() < 0.78)),
        "vessel_prefix": vessel_prefix,
        "voyage_prefix": voyage_prefix,
        "date_format": date_format,
        "hs_dotted": hs_surface_style == "dotted",
        "hs_surface_style": hs_surface_style,
        "contact_name_bare_line": rng.random() < 0.16,
        "bare_to_order_consignee": bare_to_order_consignee,
        "caption_casing": caption_casing,
        "contact_no_space": rng.random() < 0.48,
        "inline_bl_number": rng.random() < 0.30,
        "show_carrier_hq_distractor": (not unbranded_logo_only)
        and (not c0_short_non_roro)
        and (rng.random() < 0.48),
        "carrier_hq_line": ""
        if (unbranded_logo_only or c0_short_non_roro)
        else sample_carrier_hq_distractor(carrier, rng),
        "show_giant_wordmark": (not unbranded_logo_only) and (rng.random() < 0.68),
        "dense_p0_legal": (False if c0_short_non_roro else (rng.random() < 0.92)),
        # v13/v14 anti-shortcut rendering diversity
        "flat_cargo_typography": rng.random() < 0.55,
        "show_totals_bar": (not per_ctr_p0_rider_total_mode)
        and (cargo_qty_mode != "rows_only")
        and (rng.random() < 0.30),
        "inline_to_order": rng.random() < 0.50,
        "slash_ctr_rows": (len(containers) >= 1 and rng.random() < 0.18),
        "sm_placement": sm_placement,
        "ctr_id_surface_style": rng.choices(
            ["plain", "space", "hyphen", "size_prefix", "dot_hyphen"],
            weights=[0.880, 0.055, 0.015, 0.035, 0.015],
            k=1,
        )[0],
        "measure_surface_style": rng.choices(
            ["space", "nospace", "trailing3", "bare_under_hdr", "euro_dot_comma", "leading_zero"],
            weights=[0.385, 0.280, 0.120, 0.098, 0.085, 0.032],
            k=1,
        )[0],
        "stack_per_ctr_wt_above_total": bool(
            show_rows
            and (not per_ctr_p0_rider_total_mode)
            and (cargo_qty_mode == "equal")
            and rng.random() < 0.86
        ),
        # Existing material wording needs no extra repetition in the description.
        "pkg_material_in_desc": bool(
            optional_mat
            and cargo_qty_mode == "equal"
            and not omit_pkg_family
            and rng.random() < 0.65
        ),
        "keep_3_5_ctrs_on_p0": keep_3_5_ctrs_on_p0,
        "per_ctr_p0_rider_total_mode": bool(
            per_ctr_p0_rider_total_mode and cargo_qty_mode == "equal"
        ),
        "total_pkg_in_words_mode": bool(
            total_pkg_in_words_mode and cargo_qty_mode == "equal" and not omit_pkg_family
        ),
        "desc_glued_prefix_mode": desc_glued_prefix_mode,
        "desc_glued_suffix_mode": desc_glued_suffix_mode,
        "desc_repeat_mode": desc_repeat_mode,
        "desc_on_rider_only": desc_on_rider_only,
        "desc_split_p0_rider": desc_split_p0_rider,
        "repeat_hs_per_ctr": repeat_hs_per_ctr,
        "same_page_ctr_repeat": same_page_ctr_repeat,
        "cross_page_ctr_repeat": cross_page_ctr_repeat,
        "bottom_alloc_strip": bottom_alloc_strip,
        "zero_cbm_placeholder": zero_cbm_placeholder,
        "soc_container_tag": soc_container_tag,
        "ctr_count_in_pkgs_col": ctr_count_in_pkgs_col,
        "desc_disjoint_hs_interleave": rng.random() < 0.25,
        "desc_semicolon_join": rng.random() < 0.16,
        "party_glued_name_addr": party_glued_name_addr,
        "party_glued_addr_contact": party_glued_addr_contact,
        "party_disjoint_interrupted": party_disjoint_interrupted,
        "blank_route_mask_slots": [
            s_k
            for s_k, is_empty in (
                (
                    "place_of_delivery",
                    "placeOfDelivery" not in route and "finalDestination" not in route,
                ),
                ("place_of_receipt", "placeOfReceipt" not in route),
                ("pre_carriage", True),
            )
            if is_empty and rng.random() < 0.05
        ],
        "delivery_agent_in_footer": delivery_agent_placement == "footer",
        "delivery_agent_placement": delivery_agent_placement,
        "origin_placement": origin_placement,
        "sob_in_cargo": sob_only_in_cargo or (rng.random() < 0.22),
        "sob_only_in_cargo": sob_only_in_cargo,
        "invoice_date_distractor": inv_date_distractor,
        "cargo_boilerplate_hdr": rng.random() < 0.34,
        "fax_distractors": fax_distractors,
        "acid_distractor": acid_distractor,
        "acid_prefix_tin_only": acid_prefix_tin_only,
        "non_pid_reference_distractors": non_pid_reference_distractors,
        "demurrage_free_time_distractor": demurrage_free_time_distractor,
        "final_dest_in_cargo": final_dest_in_cargo,
        "corridor": corridor,
        "vin_distractor": vin_distractor,
        # v15/v26/v29/v30 REAL-149 structural parity (separate vessel/voyage ~48%, per-ctr measures, checkbox freight)
        "separate_vessel_voyage_boxes": separate_vessel_voyage_boxes,
        "freight_checkbox_mode": bool(
            freight_obj is not None
            and freight_obj.get("paymentArrangement") in ("prepaid", "collect")
            and not freight_obj.get("paymentPlace")
            and not freight_payable_keyword_distractor
            and rng.random() < 0.25
        ),
        "per_ctr_measures": per_ctr_measures,
        "dual_imperial_units": (
            not use_mt and not use_lb and (not per_ctr_p0_rider_total_mode) and rng.random() < 0.025
        ),
        "major_liner_stc_leadin": bool(
            containers
            and (not per_ctr_p0_rider_total_mode)
            and (cargo_qty_mode not in ("rows_only", "nested_different"))
            and (not omit_pkg_family)
            and unit_rng.random() < (0.32 if carrier_tier == "major_liner" else 0.16)
        ),
        "empty_payable_at_caption": bool(
            freight_obj is not None
            and not freight_obj.get("paymentPlace")
            and not freight_payable_keyword_distractor
            and rng.random() < 0.58
        ),
        "empty_forwarding_agent_box": bool(
            "forwardingAgent" not in parties and rng.random() < 0.22
        ),
        # v17-v20 Real-Train-600 parity: desc-body netWeight, calibrated ADD: (~11.5% doc-level),
        # authentic carrier corporate registration / origin-branch footer negatives (never colliding
        # with footer deliveryAgent!), and empty deliveryAgent caption!
        "net_weight_in_desc": bool(goods_item.get("netWeight") and rng.random() < 0.65),
        "party_add_prefix": {
            r_k: (rng.random() < 0.045)
            for r_k in ("shipper", "consignee", "notify", "deliveryAgent")
        },
        "empty_delivery_agent_box": bool("deliveryAgent" not in parties and rng.random() < 0.30),
        "footer_corporate_lines": (
            sample_carrier_corporate_footer(carrier, pol_name, orig_cc, rng)
            if (
                (not unbranded_logo_only)
                and rng.random() < (0.62 if "deliveryAgent" not in parties else 0.55)
            )
            else []
        ),
        "footer_carrier_contact": (
            sample_carrier_footer_contact(carrier, rng)
            if (
                (not unbranded_logo_only)
                and delivery_agent_placement != "footer"
                and rng.random() < 0.16
            )
            else ""
        ),
        # v33 calibrated to REAL-749 (~55-58% combined Place & Date of Issue vs ~42% separate Date of Issue!)
        "combined_place_date_issue": bool(
            target.get("placeOfIssue") and target.get("issueDate") and rng.random() < 0.58
        ),
        "explicit_ctr_table_hdr": bool(containers and rng.random() < 0.30),
        "unnumbered_captions_override": rng.random() < 0.78,
        "form_version_footer": (
            rng.choice(
                [
                    "Form BL-2022 Rev.03",
                    "Msk-A2 2022",
                    "Valid date to 31 December 2022",
                    "REV 04/2021 - STD TERMS",
                    "B/L-FORM-9805",
                ]
            )
            if rng.random() < 0.14
            else ""
        ),
        "cont_page_style": rng.choices(
            ["cma_repeat_hdr", "maersk_minimal", "hapag_table", "standard_rider"],
            weights=[0.28, 0.28, 0.24, 0.20],
            k=1,
        )[0],
        "repeat_ctr_summary": False,
    }
    if tare_by_id:
        render_options["ctr_tare_by_id"] = tare_by_id
    freight_cargo_only = bool(
        freight_obj is not None
        and freight_obj.get("paymentArrangement") in ("prepaid", "collect")
        and not freight_obj.get("paymentPlace")
        and not freight_payable_keyword_distractor
        and not render_options["freight_checkbox_mode"]
        and rng.random() < 0.22
    )
    render_options["freight_cargo_only"] = freight_cargo_only
    render_options["cargo_freight_stamp"] = bool(freight_cargo_only or (rng.random() < 0.20))
    scenario = {"target": order_r35_target(target), "render_options": render_options}

    # Varied rasterization DPI & scan/photocopy/noisy_scan_fax profile (calibrated to real OCR confidence spread;
    # crisp enough that PP-OCRv6 keeps punctuation legible while preserving authentic scan noise!)
    scan_profile = rng.choices(
        ["digital", "scan", "photocopy", "noisy_scan_fax"],
        weights=[0.46, 0.28, 0.14, 0.12],
        k=1,
    )[0]
    dpi = (
        rng.choice([155, 162, 170, 178])
        if scan_profile == "noisy_scan_fax"
        else (
            rng.choice([215, 230, 245])
            if scan_profile == "digital"
            else (
                rng.choice([185, 200, 215])
                if scan_profile == "scan"
                else rng.choice([175, 190, 205])
            )
        )
    )
    desc_style_hint = (
        "vehicle_or_machinery"
        if (is_bb and comm.get("package_family") in ("VEHICLE", "UNPACKAGED"))
        else rng.choices(
            [
                "standard_commercial",
                "technical_industrial_spec",
                "packing_spec_embedded",
                "multi_item_semicolon",
                "vehicle_or_machinery",
                "branded_food_or_chem",
            ],
            weights=[0.35, 0.25, 0.15, 0.10, 0.10, 0.05],
            k=1,
        )[0]
    )
    declared_pkg = pkg_rows[alloc_pkg_index]
    render_meta = {
        "dpi": dpi,
        "scan_profile": scan_profile,
        "carrier_scac": carrier["scac"],
        "orig_cc": orig_cc,
        "dest_cc": dest_cc,
        "document_type": doc_type,
        "preferred_total_pages": preferred_total_pages,
        "linguistic_context": {
            "desc_style_hint": desc_style_hint,
            "corridor": corridor,
            "orig_cc": orig_cc,
            "dest_cc": dest_cc,
            "orig_country": _COUNTRY_NAMES[orig_cc],
            "dest_country": _COUNTRY_NAMES[dest_cc],
            "pol_name": pol_name,
            "pod_name": pod_name,
            "carrier_tier": carrier_tier,
            "carrier_hq_city": str(carrier.get("hq_city") or ""),
            "carrier_hq_country": str(carrier.get("hq_country") or ""),
            "carrier_unbranded": unbranded_logo_only,
            "ukgt_phrase": goods_desc if want_dg else str(comm.get("description") or ""),
            "hs_codes": list(goods_item.get("hsCodes") or comm.get("hs_codes") or []),
            "package_family": declared_pkg.get("packageFamily", comm["package_family"]),
            "package_material": declared_pkg.get("packageMaterial"),
            "package_qualifiers": list(declared_pkg.get("packageQualifiers") or []),
            "type_of_packages": declared_pkg.get("typeOfPackages"),
            "pkg_qty": int(pkg_qty),
            "is_reefer": any(c.get("typeCategory") == "REFRIGERATED" for c in containers),
            "temp_celsius": (
                comm.get("temp_celsius")
                if any(c.get("typeCategory") == "REFRIGERATED" for c in containers)
                else None
            ),
            "is_dg": bool(dg_list),
            "dg_meta": dg_meta,
            "is_breakbulk": bool(is_bb),
            "want_goods_origin": bool(want_goods_origin),
            "goods_origin_kind": goods_origin_kind,
            "origin_placement": origin_placement,
            "marks_mode": marks_mode,
            "preserve_deterministic_marks": preserve_deterministic_marks,
            "marks_line_count": len(marks) if marks else 0,
            "handling_count": len(handling),
            "notify_mode": notify_mode,
            "bare_to_order_consignee": bool(bare_to_order_consignee),
            "preserve_consignee_name": bool(bank_consignee),
            "delivery_agent_is_carrier_subsidiary": delivery_agent_is_carrier_subsidiary,
            "party_meta": party_meta,
        },
    }
    return cond, scenario, render_meta
