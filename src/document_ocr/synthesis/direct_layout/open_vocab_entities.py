"""Scalable, 100% donor-free open-vocabulary entity, vessel, and commodity generator.

Eliminates small-pool lexical memorization when training extraction models from scratch on
pure synthetic documents. Designed to be document-type-agnostic (reusable across Bills of
Lading, Commercial Invoices, Packing Lists, Certificates of Origin, and Air Waybills) by
combining pinned public reference registries with country-authentic procedural grammars:

  - Pinned GeoNames `cities15000` (`9,154+` cities across 26 major trading economies)
  - Pinned UK Global Tariff HS6 commercial commodity phrases (`3,949` standalone commodities)
  - Pinned IMO / NOAA public cargo vessel registry (`16,356` authentic vessel names)
  - Procedural country-authentic company, street/zone/postal address, contact, phone, email,
    and synthetic maritime carrier generators (~10^8 unique combinations; zero donor leakage).
"""

from __future__ import annotations

import functools
import json
import random
import re
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from document_ocr.synthesis.direct_layout.package_policy import (
    package_declaration,
    validate_commodity_package,
)
from document_ocr.synthesis.direct_layout.party_language import (
    OFFICE_SERVICES,
    address_start,
    company_name,
    email_local_parts,
    street_line,
)

_REPO_ROOT = Path(__file__).resolve().parents[4]

DEFAULT_GEONAMES_PATH: Path = (
    _REPO_ROOT
    / "artifacts"
    / "registries"
    / "compiled"
    / "geonames-cities15000-current-v1"
    / "localities.jsonl"
)
DEFAULT_HS6_PHRASES_PATH: Path = (
    _REPO_ROOT
    / "artifacts"
    / "registries"
    / "phrases"
    / "hs6-commercial-phrases-ukgt-v4.0.1590-v1"
    / "phrases.jsonl"
)
DEFAULT_VESSEL_REGISTRY_PATH: Path = (
    _REPO_ROOT
    / "artifacts"
    / "registries"
    / "sources"
    / "vessels"
    / "public-cargo-vessel-names-20260901-v1"
    / "vessel-names.jsonl"
)

TRADING_COUNTRY_NAMES: dict[str, str] = {
    "AE": "UNITED ARAB EMIRATES",
    "AR": "ARGENTINA",
    "AU": "AUSTRALIA",
    "BD": "BANGLADESH",
    "BE": "BELGIUM",
    "BH": "BAHRAIN",
    "BR": "BRAZIL",
    "CA": "CANADA",
    "CL": "CHILE",
    "CN": "CHINA",
    "CO": "COLOMBIA",
    "DE": "GERMANY",
    "DK": "DENMARK",
    "EG": "EGYPT",
    "ES": "SPAIN",
    "FI": "FINLAND",
    "FR": "FRANCE",
    "GB": "UNITED KINGDOM",
    "GR": "GREECE",
    "HK": "HONG KONG",
    "ID": "INDONESIA",
    "IE": "IRELAND",
    "IN": "INDIA",
    "IT": "ITALY",
    "JO": "JORDAN",
    "JP": "JAPAN",
    "KR": "SOUTH KOREA",
    "KW": "KUWAIT",
    "LK": "SRI LANKA",
    "MA": "MOROCCO",
    "MX": "MEXICO",
    "MY": "MALAYSIA",
    "NL": "NETHERLANDS",
    "NO": "NORWAY",
    "NZ": "NEW ZEALAND",
    "OM": "OMAN",
    "PH": "PHILIPPINES",
    "PK": "PAKISTAN",
    "PL": "POLAND",
    "PT": "PORTUGAL",
    "QA": "QATAR",
    "RO": "ROMANIA",
    "SA": "SAUDI ARABIA",
    "SE": "SWEDEN",
    "SG": "SINGAPORE",
    "SI": "SLOVENIA",
    "TH": "THAILAND",
    "TR": "TURKEY",
    "TW": "TAIWAN",
    "US": "UNITED STATES",
    "VN": "VIETNAM",
    "ZA": "SOUTH AFRICA",
}

MAJOR_TRADING_COUNTRIES: frozenset[str] = frozenset({
    "AE", "AU", "BE", "BR", "CA", "CN", "DE", "EG", "ES", "FR", "GB", "IN", "IT",
    "JP", "KR", "MX", "MY", "NL", "PL", "SA", "SG", "TH", "TR", "US", "VN", "ZA",
})

_COUNTRY_SHORT_TAIL: dict[str, tuple[str, ...]] = {
    "AE": ("UAE", "U.A.E.", "UNITED ARAB EMIRATES"),
    "GB": ("UK", "U.K.", "UNITED KINGDOM"),
    "HK": ("HONG KONG", "HONG KONG SAR"),
    "KR": ("KOREA", "SOUTH KOREA"),
    "NZ": ("N.Z.", "NEW ZEALAND"),
    "OM": ("OMAN", "SULTANATE OF OMAN"),
    "SA": ("KSA", "SAUDI ARABIA"),
    "TW": ("TAIWAN", "TAIWAN, R.O.C."),
    "US": ("USA", "U.S.A.", "UNITED STATES"),
}

_COMPANY_PREFIXES_BY_REGION: dict[str, tuple[str, ...]] = {
    "ME": (
        "AL MANARA", "AL NAKHEEL", "AL BARAKA", "AL QASIM", "AL NOOR", "AL WADI", "AL FAJAR",
        "AL MARJAN", "AL RAWDA", "AL KHALEEJ", "AL SAFWA", "AL ZAHRA", "AL BURAQ", "AL AMAL",
        "GULF BAY", "EMIRATES TRADE", "DESERT STAR", "RED SEA", "ARABIAN PEAK", "OASIS",
        "CRESCENT BAY", "NILE DELTA", "PHARAOH", "SAHARA", "LEVANT", "MASHREQ", "QATARINA",
        "NAJD", "HEJAZ", "MAJAN", "DANA", "SIDRA", "ZAMZAM", "FALCON", "PEARL", "CORAL",
    ),
    "CN": (
        "SHANGHAI", "ZHEJIANG", "GUANGDONG", "JIANGSU", "SHANDONG", "FUJIAN", "NINGBO",
        "SHENZHEN", "QINGDAO", "SUZHOU", "HANGZHOU", "XIAMEN", "TIANJIN", "DALIAN",
        "HUAYANG", "ZHONGXIN", "JINGHUA", "DONGFANG", "HAITIAN", "SHENGDA", "YONGXING",
        "TIANHE", "GUANGMING", "XINLONG", "HENGYUAN", "RONGDA", "KANGDA", "WANLI",
        "BAOSHENG", "JINLI", "TONGDA", "LIANHE", "CHANGCHENG", "YANGTZE", "GOLDEN DRAGON",
    ),
    "EU": (
        "NORDIC", "RHEIN", "HANSEATIC", "ALPINE", "IBERIA", "ADRIATIC", "BALTIC", "DANUBE",
        "EUROPA", "CONTINENTAL", "VERITAS", "SOLARIS", "MERCURY", "RHONE", "AURELIA",
        "KRONOS", "BALTIKA", "ORION", "LIGURIA", "PRIMA", "VENTURA", "VALENCIA", "LOMBARDIA",
        "BAVARIA", "FLANDERS", "ROTTERDAM", "ANTWERP", "THAMES", "SEVERN", "VISTULA",
        "CASTILLA", "TOSCANA", "SAVOIA", "BREMEN", "WESTFALEN", "BRABANT", "CATALONIA",
    ),
    "AS": (
        "PACIFIC", "ORIENT", "SUNRISE", "LOTUS", "EMERALD", "SAPPHIRE", "CROWN", "HARBOUR",
        "SUMMIT", "CORAL BAY", "KYOTO", "OSAKA", "KANSAI", "HANKUK", "DAEHAN", "SEJONG",
        "MALACCA", "STRAITS", "NUSANTARA", "MEKONG", "SAIGON", "SIAM", "CHAO PHRAYA",
        "BHARAT", "DECCAN", "INDUS", "MAHARASHTRA", "GUJARAT", "VINDHYA", "SHAKTI",
        "SURYA", "KAVERI", "GANGA", "NARMADA", "SHINSEI", "TOYO", "DAISHIN", "HYOSUNG",
    ),
    "AM": (
        "ATLANTIC", "PACIFIC", "MIDWEST", "HEARTLAND", "SUMMIT", "FRONTIER", "CASCADE",
        "SIERRA", "PIONEER", "LIBERTY", "KEYSTONE", "BEACON", "HARBOR", "IRONWOOD",
        "REDWOOD", "GRANITE", "STERLING", "OAKRIDGE", "MAPLE LEAF", "BOREAL", "ANDES",
        "PAULISTA", "ATLANTICO", "BRASILIA", "SUL", "AZTECA", "MONTERREY", "VERACRUZ",
        "SOUTHERN CROSS", "TASMAN", "OUTBACK", "CAPE", "HIGHVELD", "PROTEA", "KAROO",
    ),
    "TR": (
        "ANATOLIA", "BOSPHORUS", "MARMARA", "AEGEAN", "AKDENIZ", "KARADENIZ", "YILDIZ",
        "DEMIR", "KAYA", "OZTURK", "GUNES", "AYDIN", "CEYLAN", "DOGAN", "SAHIN",
        "KARTAL", "ASLAN", "AKSOY", "ERDEM", "TEKIN", "BAYRAK", "OZCAN", "TURKUAZ",
    ),
}

_COUNTRY_TO_REGION: dict[str, str] = {
    "AE": "ME", "BH": "ME", "EG": "ME", "JO": "ME", "KW": "ME", "MA": "ME", "OM": "ME", "QA": "ME", "SA": "ME",
    "CN": "CN", "HK": "CN", "TW": "CN",
    "BE": "EU", "DE": "EU", "DK": "EU", "ES": "EU", "FI": "EU", "FR": "EU", "GB": "EU", "GR": "EU",
    "IE": "EU", "IT": "EU", "NL": "EU", "NO": "EU", "PL": "EU", "PT": "EU", "RO": "EU", "SE": "EU", "SI": "EU",
    "BD": "AS", "ID": "AS", "IN": "AS", "JP": "AS", "KR": "AS", "LK": "AS", "MY": "AS", "PH": "AS",
    "PK": "AS", "SG": "AS", "TH": "AS", "VN": "AS",
    "AR": "AM", "AU": "AM", "BR": "AM", "CA": "AM", "CL": "AM", "CO": "AM", "MX": "AM", "NZ": "AM", "US": "AM", "ZA": "AM",
    "TR": "TR",
}

_INDUSTRY_CORES: tuple[str, ...] = (
    "TRADING", "INDUSTRIAL", "MANUFACTURING", "EXPORTS", "IMPORTS", "IMPORT & EXPORT",
    "COMMODITIES", "MATERIALS", "CHEMICALS", "POLYMERS", "TEXTILES", "APPAREL",
    "MACHINERY", "ENGINEERING", "ELECTRONICS", "COMPONENTS", "AUTOMOTIVE", "PARTS",
    "FOODS", "AGRIBUSINESS", "BEVERAGES", "PACKAGING", "PAPER & PULP", "METALS",
    "STEELWORKS", "ALUMINIUM", "CERAMICS", "GLASSWORKS", "BUILDING MATERIALS",
    "PHARMA", "HEALTHCARE", "LOGISTICS", "FREIGHT", "SUPPLY CHAIN", "DISTRIBUTION",
    "GLOBAL TRADE", "GENERAL TRADING", "ENTERPRISES", "SOLUTIONS", "TECHNOLOGIES",
    "HARDWARE", "EQUIPMENT", "PLASTICS", "RUBBER", "FURNITURE", "TIMBER", "MINERALS",
    "ENERGY", "SOLAR", "CABLES", "INSTRUMENTS", "OPTICS", "MARINE", "PETROCHEMICALS",
)

_LEGAL_SUFFIX_BY_CC: dict[str, tuple[str, ...]] = {
    "AE": ("LLC", "L.L.C.", "FZE", "FZCO", "FZ-LLC", "EST."),
    "AR": ("S.A.", "S.R.L."),
    "AU": ("PTY LTD", "PTY. LTD.", "LIMITED"),
    "BD": ("LTD.", "LIMITED", "PVT. LTD."),
    "BE": ("NV", "BV", "S.A.", "SRL"),
    "BH": ("W.L.L.", "B.S.C.", "CO. W.L.L."),
    "BR": ("LTDA", "LTDA.", "S.A.", "EIRELI"),
    "CA": ("INC.", "LTD.", "CORP."),
    "CL": ("LTDA.", "S.A.", "SPA"),
    "CN": ("CO., LTD.", "CO., LTD", "LTD.", "CO. LTD."),
    "CO": ("S.A.S.", "S.A.", "LTDA."),
    "DE": ("GMBH", "GMBH & CO. KG", "AG"),
    "DK": ("A/S", "APS"),
    "EG": ("S.A.E.", "CO.", "SAE", "COMPANY", "LLC"),
    "ES": ("S.L.", "S.A.", "S.L.U."),
    "FI": ("OY", "OYJ"),
    "FR": ("S.A.S.", "S.A.R.L.", "S.A."),
    "GB": ("LTD", "LIMITED", "PLC", "LLP"),
    "GR": ("S.A.", "LTD.", "IKE"),
    "HK": ("LIMITED", "LTD.", "CO., LIMITED"),
    "ID": ("PT", "TBK", "CO., LTD."),
    "IE": ("LTD", "LIMITED", "DAC"),
    "IN": ("PVT. LTD.", "PRIVATE LIMITED", "PVT LTD", "LLP", "LIMITED"),
    "IT": ("S.R.L.", "S.P.A.", "S.A.S."),
    "JO": ("CO.", "LTD.", "COMPANY"),
    "JP": ("CO., LTD.", "CORPORATION", "INC.", "K.K."),
    "KR": ("CO., LTD.", "CORP.", "INC."),
    "KW": ("W.L.L.", "K.S.C.", "COMPANY"),
    "LK": ("(PVT) LTD", "PLC", "LIMITED"),
    "MA": ("S.A.R.L.", "S.A."),
    "MX": ("S.A. DE C.V.", "S. DE R.L. DE C.V."),
    "MY": ("SDN. BHD.", "SDN BHD", "BHD."),
    "NL": ("B.V.", "N.V.", "HOLDING B.V."),
    "NO": ("AS", "ASA"),
    "NZ": ("LIMITED", "LTD."),
    "OM": ("LLC", "L.L.C.", "S.A.O.G.", "LTD."),
    "PH": ("INC.", "CORP.", "CORPORATION"),
    "PK": ("(PVT.) LTD.", "LIMITED", "PVT LTD"),
    "PL": ("SP. Z O.O.", "S.A."),
    "PT": ("LDA.", "S.A."),
    "QA": ("W.L.L.", "LLC", "WLL"),
    "RO": ("S.R.L.", "S.A."),
    "SA": ("CO. LTD.", "EST.", "LLC", "COMPANY"),
    "SE": ("AB", "AKTIEBOLAG"),
    "SG": ("PTE. LTD.", "PTE LTD", "HOLDINGS PTE LTD"),
    "SI": ("D.O.O.", "D.D."),
    "TH": ("CO., LTD.", "PUBLIC CO., LTD."),
    "TR": ("A.S.", "LTD. STI.", "SAN. VE TIC. A.S.", "DIS TICARET LTD."),
    "TW": ("CO., LTD.", "CORP.", "ENTERPRISE CO., LTD."),
    "US": ("INC.", "LLC", "CORP.", "CORPORATION", "CO."),
    "VN": ("CO., LTD.", "JSC", "COMPANY LIMITED"),
    "ZA": ("(PTY) LTD", "PTY LTD", "LIMITED"),
}

_STREET_NOUNS: tuple[str, ...] = (
    "INDUSTRIAL", "COMMERCE", "HARBOR", "PORT", "TRADE", "LOGISTICS", "ENTERPRISE",
    "MANUFACTURING", "CENTURY", "VICTORY", "LIBERTY", "MERIDIAN", "HORIZON", "SUMMIT",
    "PROGRESS", "UNITY", "PACIFIC", "ATLANTIC", "CENTRAL", "NORTHERN", "SOUTHERN",
    "EASTERN", "WESTERN", "MARKET", "STATION", "CANAL", "RIVER", "BRIDGE", "GARDEN",
    "PARK", "VALLEY", "RIDGE", "BAY", "COAST", "EXPORT", "CUSTOMS", "TERMINAL",
    "TECH", "INNOVATION", "SCIENCE", "ENERGY", "METROPOLITAN", "CROWN", "ROYAL",
)

_STREET_TYPES_BY_CC: dict[str, tuple[str, ...]] = {
    "DE": ("STRASSE", "ALLEE", "WEG", "RING", "DAMM", "PLATZ"),
    "FR": ("RUE", "AVENUE", "BOULEVARD", "QUAI", "ZONE INDUSTRIELLE"),
    "ES": ("CALLE", "AVENIDA", "POLIGONO INDUSTRIAL", "PASEO", "CARRETERA"),
    "IT": ("VIA", "VIALE", "CORSO", "ZONA INDUSTRIALE", "STRADA"),
    "BR": ("AV.", "RUA", "RODOVIA", "DISTRITO INDUSTRIAL", "ALAMEDA"),
    "MX": ("AV.", "CALLE", "BLVD.", "PARQUE INDUSTRIAL", "CALZADA"),
    "NL": ("WEG", "STRAAT", "LAAN", "KADE", "HAVENNUMMER"),
    "TR": ("CADDESI", "SOKAK", "ORGANIZE SANAYI BOLGESI", "BULVARI"),
    "CN": ("ROAD", "RD.", "AVE.", "INDUSTRIAL PARK", "HIGH-TECH ZONE", "DEVELOPMENT ZONE"),
    "AE": ("FREE ZONE", "INDUSTRIAL AREA", "BUSINESS BAY", "ROAD", "PORT ZONE", "INVESTMENT PARK"),
    "SA": ("INDUSTRIAL CITY", "KING FAHD RD.", "PORT ROAD", "COMMERCIAL DISTRICT"),
    "EG": ("INDUSTRIAL ZONE", "STREET", "ST.", "FREE ZONE", "INVESTMENT AREA", "CORNICHE"),
}
_DEFAULT_STREET_TYPES: tuple[str, ...] = (
    "ROAD", "RD.", "STREET", "ST.", "AVENUE", "AVE.", "BOULEVARD", "BLVD.",
    "INDUSTRIAL PARK", "BUSINESS PARK", "DRIVE", "WAY", "LANE",
)

_UNIT_PREFIXES: tuple[str, ...] = (
    "SUITE", "UNIT", "FLOOR", "ROOM", "BLDG", "BUILDING", "WAREHOUSE", "PLOT", "LOT",
    "OFFICE", "BLOCK", "NO.", "SHED", "GATE", "HALL",
)

_FIRST_NAMES: tuple[str, ...] = (
    "AHMED", "MOHAMMED", "OMAR", "TARIQ", "FATIMA", "LAYLA", "KHALID", "RASHID", "YOUSSEF",
    "WEI", "JING", "CHEN", "MIN", "LIN", "HUI", "YANG", "XIN", "STACY", "KEVIN", "GRACE",
    "LUKAS", "ANNA", "MARKUS", "ELENA", "STEFAN", "CLAIRE", "MATTEO", "SOFIA", "CARLOS",
    "MARIA", "PIERRE", "JAN", "PIOTR", "DAVID", "SARAH", "MICHAEL", "EMILY", "JAMES",
    "RAJESH", "PRIYA", "VIKRAM", "ANITA", "KENJI", "YUKI", "MINJUN", "JIYEON", "ARIF",
    "SITI", "SOMCHAI", "NGUYEN", "MEHMET", "ZEYNEP", "BURAK", "RAFAEL", "CAMILA", "THABO",
)

_LAST_NAMES: tuple[str, ...] = (
    "AL MANSOURI", "AL HASHIMI", "AL ZAABI", "AL HARBI", "HASSAN", "IBRAHIM", "MANSOUR",
    "ZHANG", "WANG", "LI", "LIU", "ZHAO", "HUANG", "ZHOU", "WU", "SUN", "XU",
    "MULLER", "SCHMIDT", "WEBER", "ROSSI", "BIANCHI", "GARCIA", "LOPEZ", "MARTIN",
    "DE VRIES", "JANSEN", "NOWAK", "KOWALSKI", "SMITH", "TAYLOR", "WILSON", "BROWN",
    "PATEL", "SHARMA", "MEHTA", "NAIR", "TANAKA", "SATO", "KIM", "PARK", "LEE",
    "TAN", "LIM", "WONG", "RAHMAN", "YILMAZ", "KAYA", "DEMIR", "SILVA", "SANTOS", "BOTHA",
)

_PHONE_DIAL_BY_CC: dict[str, tuple[str, int, int]] = {
    "AE": ("+971", 1, 7), "AR": ("+54", 2, 8), "AU": ("+61", 1, 8), "BD": ("+880", 2, 7),
    "BE": ("+32", 1, 7), "BH": ("+973", 0, 8), "BR": ("+55", 2, 8), "CA": ("+1", 3, 7),
    "CL": ("+56", 1, 8), "CN": ("+86", 3, 8), "CO": ("+57", 1, 7), "DE": ("+49", 2, 7),
    "DK": ("+45", 0, 8), "EG": ("+20", 2, 8), "ES": ("+34", 2, 7), "FI": ("+358", 1, 7),
    "FR": ("+33", 1, 8), "GB": ("+44", 2, 8), "GR": ("+30", 2, 8), "HK": ("+852", 0, 8),
    "ID": ("+62", 2, 7), "IE": ("+353", 1, 7), "IN": ("+91", 2, 8), "IT": ("+39", 3, 7),
    "JO": ("+962", 1, 7), "JP": ("+81", 2, 8), "KR": ("+82", 2, 8), "KW": ("+965", 0, 8),
    "LK": ("+94", 2, 7), "MA": ("+212", 2, 7), "MX": ("+52", 2, 8), "MY": ("+60", 2, 7),
    "NL": ("+31", 2, 7), "NO": ("+47", 0, 8), "NZ": ("+64", 1, 7), "OM": ("+968", 0, 8),
    "PH": ("+63", 1, 7), "PK": ("+92", 2, 7), "PL": ("+48", 2, 7), "PT": ("+351", 2, 7),
    "QA": ("+974", 0, 8), "RO": ("+40", 2, 7), "SA": ("+966", 2, 7), "SE": ("+46", 1, 7),
    "SG": ("+65", 0, 8), "SI": ("+386", 1, 7), "TH": ("+66", 2, 7), "TR": ("+90", 3, 7),
    "TW": ("+886", 1, 8), "US": ("+1", 3, 7), "VN": ("+84", 2, 8), "ZA": ("+27", 2, 7),
}

_FREEMAIL_DOMAINS: tuple[str, ...] = (
    "gmail.com", "outlook.com", "hotmail.com", "yahoo.com", "163.com", "qq.com", "live.com",
)
_BIZ_TLDS: tuple[str, ...] = ("com", "net", "co", "org", "biz")
_CC_TLDS: dict[str, tuple[str, ...]] = {
    "AE": ("ae", "com", "co"),
    "EG": ("com.eg", "eg", "com"),
    "CN": ("com.cn", "cn", "com"),
    "DE": ("de", "com"),
    "GB": ("co.uk", "uk", "com"),
    "SG": ("com.sg", "sg", "com"),
    "BR": ("com.br", "com"),
    "TR": ("com.tr", "com"),
    "AU": ("com.au", "com"),
    "IN": ("co.in", "in", "com"),
    "JP": ("co.jp", "jp", "com"),
    "KR": ("co.kr", "kr", "com"),
    "FR": ("fr", "com"),
    "IT": ("it", "com"),
    "NL": ("nl", "com"),
    "ES": ("es", "com"),
    "SA": ("com.sa", "sa", "com"),
    "US": ("com", "us", "net"),
}
_MAILBOX_ROLES: tuple[str, ...] = (
    "export", "import", "shipping", "docs", "logistics", "ops", "sales", "trade", "customs", "info", "freight",
)

# Preserve uppercase acronyms when rendering natural Mixed/Title-case company names, addresses, or goods
_KEEP_UPPER_WORDS: frozenset[str] = frozenset({
    "LLC", "L.L.C.", "FZE", "FZCO", "LTD", "LTD.", "CO.", "CO.,", "INC", "INC.", "CORP", "CORP.",
    "PLC", "LLP", "GMBH", "AG", "NV", "BV", "B.V.", "N.V.", "S.A.", "S.A.E.", "S.P.A.", "S.R.L.",
    "S.L.", "S.L.U.", "S.A.S.", "S.A.R.L.", "PVT.", "PTY.", "PTY", "SDN.", "BHD.", "PTE.", "K.K.",
    "A.S.", "JSC", "LTDA", "LTDA.", "EST.", "UAE", "U.A.E.", "USA", "U.S.A.", "UK", "U.K.", "KSA",
    "P.O.", "PO", "NO.", "ST.", "RD.", "AVE.", "BLVD.", "B/L", "M/V", "MV", "FCL", "LCL", "CY",
    "CFS", "HS", "H.S.", "ISO", "PVC", "HDPE", "LDPE", "PET", "PP", "ABS", "LED", "LCD", "AC", "DC",
    "CNC", "OEM", "USD", "EUR", "AED", "KG", "KGS", "MT", "CBM", "M3", "SOLAS", "VGM", "IMDG", "UN",
    "VAT", "TRN", "EORI", "CNPJ", "ABN", "EIN", "GST", "GSTIN", "IEC", "USCI", "TAX", "ID", "TEL",
    "FAX", "EMAIL", "ATTN", "SCAC", "FMC", "NVOCC", "N/M", "STC", "SLAC", "THC", "BAF", "CAF", "PSS",
    "POL", "POD", "CNTR", "TEU", "FEU", "MBL", "HBL", "AWB", "BL", "B/LS", "BS/L", "G.W.", "N.W.",
})
_SMALL_TITLE_WORDS: frozenset[str] = frozenset({
    "of", "and", "or", "for", "to", "in", "on", "at", "by", "with", "without", "from", "the",
    "a", "an", "per", "as", "if", "so", "de", "da", "do", "du", "del", "di", "la", "le", "ve", "van",
})

# HS2 chapter -> (allowed_package_families, unit_kg_range, unit_cbm_range, is_reefer, is_breakbulk)
_HS2_PACKAGING: dict[str, tuple[tuple[str, ...], tuple[float, float], tuple[float, float], bool, bool]] = {
    # Frozen/chilled food & dairy -> reefer eligible
    "02": (("CARTON", "BOX", "PALLET", "PACKAGE"), (15.0, 28.0), (0.03, 0.08), True, False),
    "03": (("CARTON", "BOX", "PACKAGE", "BAG"), (10.0, 25.0), (0.02, 0.06), True, False),
    "04": (("CARTON", "BAG", "PALLET", "DRUM"), (18.0, 30.0), (0.03, 0.08), True, False),
    "07": (("CARTON", "BAG", "CRATE", "PALLET"), (12.0, 25.0), (0.03, 0.07), True, False),
    "08": (("CARTON", "CRATE", "PALLET", "BOX"), (12.0, 22.0), (0.03, 0.07), True, False),
    "16": (("CARTON", "PALLET", "CASE", "PACKAGE"), (12.0, 24.0), (0.02, 0.06), True, False),
    # Bulk agri / grains / sugar / feed / coffee
    "09": (("BAG", "CARTON", "PALLET", "PACKAGE"), (25.0, 60.0), (0.04, 0.12), False, False),
    "10": (("BAG", "BULK", "PALLET", "PACKAGE"), (25.0, 50.0), (0.04, 0.10), False, False),
    "11": (("BAG", "PALLET", "PACKAGE"), (25.0, 50.0), (0.04, 0.09), False, False),
    "12": (("BAG", "BALE", "PALLET", "PACKAGE"), (25.0, 55.0), (0.05, 0.12), False, False),
    "15": (("DRUM", "INTERMEDIATE_BULK_CONTAINER", "CARTON", "JERRICAN", "PACKAGE"), (180.0, 240.0), (0.20, 0.35), False, False),
    "17": (("BAG", "PALLET", "CARTON", "PACKAGE"), (25.0, 50.0), (0.04, 0.09), False, False),
    "20": (("CARTON", "PALLET", "CASE", "DRUM"), (14.0, 28.0), (0.02, 0.06), False, False),
    "21": (("CARTON", "PALLET", "BAG", "PACKAGE"), (12.0, 25.0), (0.03, 0.07), False, False),
    "22": (("CARTON", "PALLET", "CASE", "PACKAGE"), (12.0, 24.0), (0.02, 0.05), False, False),
    "23": (("BAG", "PALLET", "BULK", "PACKAGE"), (25.0, 50.0), (0.04, 0.10), False, False),
    # Minerals, chemicals, polymers
    "25": (("BAG", "PALLET", "BULK", "PACKAGE"), (40.0, 1000.0), (0.05, 0.90), False, True),
    "27": (("DRUM", "INTERMEDIATE_BULK_CONTAINER", "BAG", "PACKAGE"), (180.0, 250.0), (0.20, 0.35), False, False),
    "28": (("BAG", "DRUM", "PALLET", "INTERMEDIATE_BULK_CONTAINER"), (25.0, 220.0), (0.04, 0.30), False, False),
    "29": (("DRUM", "BAG", "INTERMEDIATE_BULK_CONTAINER", "PALLET"), (25.0, 220.0), (0.04, 0.30), False, False),
    "30": (("CARTON", "PALLET", "BOX", "PACKAGE"), (8.0, 22.0), (0.03, 0.08), True, False),
    "32": (("DRUM", "BUCKET", "CAN", "JERRICAN", "PALLET", "CARTON"), (20.0, 210.0), (0.03, 0.28), False, False),
    "33": (("CARTON", "PALLET", "BOX", "PACKAGE"), (10.0, 24.0), (0.03, 0.07), False, False),
    "34": (("CARTON", "DRUM", "BAG", "PALLET"), (15.0, 45.0), (0.03, 0.09), False, False),
    "38": (("DRUM", "INTERMEDIATE_BULK_CONTAINER", "BAG", "PALLET"), (25.0, 220.0), (0.04, 0.30), False, False),
    "39": (("BAG", "PALLET", "CARTON", "ROLL", "PACKAGE"), (25.0, 120.0), (0.05, 0.30), False, False),
    "40": (("PALLET", "BUNDLE", "CARTON", "PIECE", "PACKAGE"), (20.0, 85.0), (0.05, 0.25), False, False),
    # Wood, paper, textiles
    "44": (("BUNDLE", "CRATE", "PALLET", "PACKAGE"), (450.0, 1400.0), (0.80, 2.20), False, True),
    "48": (("ROLL", "REEL", "PALLET", "CARTON", "PACKAGE"), (80.0, 650.0), (0.15, 1.10), False, False),
    "52": (("BALE", "ROLL", "CARTON", "PACKAGE"), (35.0, 220.0), (0.12, 0.65), False, False),
    "54": (("CARTON", "ROLL", "BALE", "PALLET"), (22.0, 85.0), (0.08, 0.28), False, False),
    "55": (("BALE", "CARTON", "ROLL", "PACKAGE"), (30.0, 210.0), (0.10, 0.55), False, False),
    "58": (("ROLL", "CARTON", "BALE", "PACKAGE"), (18.0, 55.0), (0.07, 0.22), False, False),
    "61": (("CARTON", "PACKAGE", "BOX"), (10.0, 22.0), (0.05, 0.12), False, False),
    "62": (("CARTON", "PACKAGE", "BOX"), (10.0, 22.0), (0.05, 0.12), False, False),
    "63": (("BALE", "CARTON", "BAG", "PACKAGE"), (15.0, 65.0), (0.06, 0.22), False, False),
    "64": (("CARTON", "PACKAGE", "PALLET"), (12.0, 24.0), (0.06, 0.14), False, False),
    # Stone, ceramic, glass, metals
    "68": (("CRATE", "PALLET", "BUNDLE", "PACKAGE"), (450.0, 1300.0), (0.45, 1.40), False, True),
    "69": (("PALLET", "CARTON", "CRATE", "PACKAGE"), (22.0, 1100.0), (0.03, 1.10), False, False),
    "70": (("CRATE", "CASE", "PALLET", "CARTON"), (30.0, 1200.0), (0.06, 1.20), False, False),
    "72": (("BUNDLE", "COIL", "PALLET", "PIECE", "PACKAGE"), (650.0, 3200.0), (0.35, 1.80), False, True),
    "73": (("BUNDLE", "CRATE", "PALLET", "CASE", "PIECE", "PACKAGE"), (80.0, 950.0), (0.12, 1.40), False, True),
    "74": (("BUNDLE", "COIL", "PALLET", "CRATE"), (250.0, 1200.0), (0.20, 0.90), False, False),
    "76": (("BUNDLE", "PALLET", "CRATE", "COIL", "PACKAGE"), (180.0, 900.0), (0.35, 1.60), False, False),
    # Machinery, electrical, vehicles, furniture
    "82": (("CARTON", "BOX", "PALLET", "CASE"), (14.0, 38.0), (0.02, 0.09), False, False),
    "83": (("CARTON", "PALLET", "BOX", "PACKAGE"), (14.0, 42.0), (0.03, 0.10), False, False),
    "84": (("CRATE", "CASE", "PALLET", "UNIT", "PIECE", "PACKAGE"), (85.0, 1800.0), (0.25, 3.80), False, True),
    "85": (("CARTON", "PALLET", "CASE", "CRATE", "REEL", "PACKAGE"), (14.0, 140.0), (0.04, 0.45), False, False),
    "87": (("UNIT", "VEHICLE", "CARTON", "PALLET", "CRATE", "PACKAGE"), (20.0, 1650.0), (0.05, 8.50), False, True),
    "90": (("CARTON", "CASE", "BOX", "PALLET"), (10.0, 45.0), (0.04, 0.18), False, False),
    "94": (("CARTON", "PACKAGE", "PALLET", "PIECE"), (16.0, 55.0), (0.10, 0.38), False, False),
    "95": (("CARTON", "PACKAGE", "BOX"), (10.0, 24.0), (0.06, 0.16), False, False),
}

_MATERIAL_COMPATIBLE_FAMILIES: dict[str, tuple[str, ...]] = {
    "PALLET": ("WOOD", "PLASTIC"),
    "BAG": ("PLASTIC", "PAPER", "TEXTILE"),
    "SACK": ("PAPER", "PLASTIC", "TEXTILE"),
    "DRUM": ("STEEL", "PLASTIC", "FIBRE", "FIBRE", "METAL", "ALUMINIUM"),
    "BOX": ("WOOD", "FIBREBOARD", "PLASTIC", "CARDBOARD", "PLYWOOD"),
    "CARTON": ("CARDBOARD", "FIBREBOARD"),
    "CRATE": ("WOOD", "PLASTIC", "PLYWOOD"),
    "CASE": ("WOOD", "PLYWOOD", "STEEL", "METAL"),
    "JERRICAN": ("PLASTIC", "STEEL", "METAL"),
    "BOTTLE": ("GLASS", "GLASS", "PLASTIC"),
    "BARREL": ("WOOD", "STEEL", "PLASTIC"),
    "CASK": ("WOOD",),
    "CAN": ("METAL", "STEEL", "ALUMINIUM", "ALUMINIUM"),
    "BUCKET": ("PLASTIC", "METAL", "STEEL"),
    "CYLINDER": ("STEEL", "ALUMINIUM", "METAL"),
    "INTERMEDIATE_BULK_CONTAINER": ("PLASTIC", "STEEL", "METAL", "ALUMINIUM", "FIBREBOARD"),
    "REEL": ("WOOD", "PLASTIC", "STEEL"),
    "TRAY": ("PLASTIC", "CARDBOARD", "WOOD"),
    "TUBE": ("CARDBOARD", "PLASTIC", "ALUMINIUM", "FIBRE"),
    "OCTABIN": ("CARDBOARD", "FIBREBOARD"),
    "BIN": ("PLASTIC", "WOOD", "STEEL"),
    "SKID": ("WOOD", "PLASTIC"),
    "OTHER_PACKAGE_TYPE": ("GLASS", "GLASS", "WOOD", "PLASTIC", "METAL"),
}

_QUALIFIER_COMPATIBLE_FAMILIES: dict[str, tuple[str, ...]] = {
    "BAG": ("MULTI_WALL", "FLEXIBLE", "JUMBO", "SUPER_BULK"),
    "SACK": ("MULTI_WALL", "FLEXIBLE", "JUMBO"),
    "DRUM": ("OPEN_HEAD", "CLOSED_HEAD"),
    "JERRICAN": ("OPEN_HEAD", "CLOSED_HEAD"),
    "INTERMEDIATE_BULK_CONTAINER": ("RIGID", "FLEXIBLE"),
    "BALE": ("COMPRESSED", "NON_COMPRESSED"),
    "BULK": ("SOLID_BULK", "LIQUID_BULK"),
    "UNPACKAGED": ("SINGLE_UNIT",),
    "FLEXIBAG": ("FLEXIBLE", "LIQUID_BULK"),
    "FLEXITANK": ("FLEXIBLE", "LIQUID_BULK"),
    "TANK": ("RIGID", "LIQUID_BULK"),
    "BOX": ("RIGID",),
    "OCTABIN": ("RIGID", "SUPER_BULK"),
}

_OTHER_PACKAGE_NOUNS: tuple[str, ...] = (
    "CARBOYS",
    "KEGS",
    "HAMPERS",
    "DEMIJOHNS",
    "JARS",
    "PAILS",
    "BASKETS",
    "CHESTS",
)

# Full 44-family R35 maritime-calibrated package catalog:
# (family, weight, hs2_chapters, qty_range, kg_range, cbm_range, allow_reefer, allow_breakbulk)
_R35_ALL_FAMILY_CATALOG: tuple[
    tuple[str, float, tuple[str, ...], tuple[int, int], tuple[float, float], tuple[float, float], bool, bool],
    ...,
] = (
    # Head (7 families ~ 70% weight before reefer/bb conditioning)
    ("PACKAGE", 23.0, ("39", "61", "62", "73", "83", "84", "85", "94"), (25, 950), (14.0, 48.0), (0.04, 0.14), True, True),
    ("PALLET", 16.5, ("04", "08", "20", "28", "30", "39", "69", "84", "85"), (8, 42), (320.0, 950.0), (0.80, 1.85), True, True),
    ("CARTON", 13.0, ("02", "03", "07", "08", "16", "20", "30", "33", "61", "62", "64", "85", "95"), (120, 2400), (10.0, 26.0), (0.02, 0.08), True, False),
    ("BAG", 7.0, ("09", "10", "11", "17", "23", "25", "28", "39"), (160, 2000), (20.0, 55.0), (0.03, 0.11), False, True),
    ("DRUM", 4.0, ("15", "20", "27", "28", "29", "32", "34", "38"), (40, 180), (180.0, 240.0), (0.20, 0.34), True, False),
    ("BOX", 3.5, ("02", "03", "08", "30", "33", "61", "82", "90"), (60, 1800), (12.0, 32.0), (0.03, 0.09), True, False),
    ("PIECE", 3.2, ("40", "72", "73", "84", "94"), (6, 280), (22.0, 480.0), (0.06, 0.85), False, True),
    # Mid (10 families ~ 17%)
    ("ROLL", 2.0, ("39", "48", "52", "54", "58"), (18, 220), (45.0, 420.0), (0.10, 0.85), False, False),
    ("BUNDLE", 2.0, ("40", "44", "68", "72", "73", "74", "76"), (10, 85), (280.0, 1100.0), (0.35, 1.60), False, True),
    ("UNIT", 1.8, ("84", "85", "87"), (1, 12), (450.0, 2400.0), (1.20, 6.50), False, True),
    ("CASE", 1.8, ("16", "20", "22", "70", "73", "82", "84", "85", "90"), (10, 120), (40.0, 420.0), (0.10, 1.10), True, True),
    ("INTERMEDIATE_BULK_CONTAINER", 1.7, ("15", "27", "28", "29", "38"), (8, 24), (850.0, 1150.0), (1.00, 1.25), False, False),
    ("CRATE", 1.7, ("07", "08", "44", "68", "69", "70", "73", "84", "87"), (6, 65), (120.0, 950.0), (0.30, 1.90), True, True),
    ("UNPACKAGED", 1.6, ("72", "73", "84", "87"), (1, 8), (1200.0, 6500.0), (2.20, 12.0), False, True),
    ("BALE", 1.5, ("12", "52", "55", "58", "63"), (28, 180), (110.0, 260.0), (0.28, 0.72), False, False),
    ("BULK", 1.8, ("10", "23", "25"), (1, 20), (1200.0, 8500.0), (1.40, 12.0), False, True),
    ("VEHICLE", 1.3, ("87",), (1, 6), (1350.0, 4200.0), (8.50, 22.0), False, True),
    # All 26 Tail Closed Families (~0.45% each -> ~11.7%)
    ("REEL", 0.55, ("48", "73", "74", "85"), (6, 48), (180.0, 750.0), (0.30, 1.25), False, True),
    ("COIL", 0.55, ("72", "74", "76"), (4, 24), (800.0, 3200.0), (0.45, 1.60), False, True),
    ("SKID", 0.50, ("44", "68", "72", "73", "84"), (6, 36), (350.0, 1100.0), (0.65, 1.80), False, True),
    ("SACK", 0.50, ("09", "10", "11", "17", "23", "25"), (140, 1400), (25.0, 50.0), (0.04, 0.10), False, False),
    ("JERRICAN", 0.50, ("15", "28", "29", "32", "34", "38"), (80, 720), (20.0, 32.0), (0.03, 0.05), False, False),
    ("CYLINDER", 0.50, ("27", "28", "29", "73"), (16, 140), (45.0, 95.0), (0.08, 0.18), False, False),
    ("LOT", 0.45, ("73", "84", "85", "90"), (1, 12), (400.0, 2800.0), (0.80, 4.50), False, True),
    ("SET", 0.45, ("82", "84", "85", "90", "94"), (4, 65), (35.0, 280.0), (0.12, 0.85), False, True),
    ("FLEXITANK", 0.45, ("15", "20", "22", "27", "29", "38"), (1, 4), (18000.0, 24000.0), (19.0, 24.0), False, False),
    ("FLEXIBAG", 0.45, ("15", "20", "22", "29", "38"), (1, 6), (14000.0, 22000.0), (15.0, 22.0), False, False),
    ("SLAB", 0.45, ("68", "72", "76"), (6, 40), (450.0, 1600.0), (0.30, 1.10), False, True),
    ("BLOCK", 0.45, ("25", "68", "76"), (2, 18), (1100.0, 4500.0), (0.50, 2.20), False, True),
    ("OCTABIN", 0.45, ("28", "29", "39"), (12, 32), (650.0, 1100.0), (1.00, 1.50), False, False),
    ("BIN", 0.45, ("07", "08", "39", "73", "84"), (10, 60), (220.0, 680.0), (0.55, 1.35), True, False),
    ("RACK", 0.45, ("70", "73", "84", "87"), (4, 28), (420.0, 1300.0), (0.85, 2.40), False, True),
    ("TANK", 0.45, ("27", "28", "29", "38"), (1, 4), (16000.0, 23500.0), (18.0, 24.0), False, False),
    ("BARREL", 0.45, ("15", "20", "22", "27", "38"), (24, 140), (160.0, 230.0), (0.20, 0.32), False, False),
    ("BOTTLE", 1.25, ("20", "22", "28", "30", "33", "70"), (200, 3200), (1.2, 4.5), (0.004, 0.015), False, False),
    ("BUCKET", 0.45, ("15", "20", "32", "34", "38"), (120, 960), (16.0, 28.0), (0.025, 0.05), False, False),
    ("CAN", 0.45, ("15", "16", "20", "22", "32", "34"), (240, 2800), (4.5, 18.0), (0.008, 0.03), False, False),
    ("CASK", 0.45, ("02", "03", "20", "22"), (16, 110), (140.0, 260.0), (0.22, 0.38), True, False),
    ("INGOT", 0.45, ("72", "74", "76"), (20, 180), (120.0, 650.0), (0.04, 0.20), False, True),
    ("PARCEL", 0.45, ("30", "61", "62", "85", "90"), (24, 320), (8.0, 24.0), (0.03, 0.09), False, False),
    ("SHEET", 0.45, ("39", "44", "48", "70", "72", "76"), (30, 420), (35.0, 160.0), (0.05, 0.25), False, True),
    ("TRAY", 0.45, ("07", "08", "16", "20", "39", "85"), (160, 1600), (6.0, 18.0), (0.02, 0.05), True, False),
    ("TUBE", 0.45, ("39", "48", "73", "74", "76"), (40, 480), (18.0, 95.0), (0.04, 0.22), False, True),
    # Safety-valve OTHER_PACKAGE_TYPE (~0.25-0.30%, matching REAL-149's 0.0% while keeping schema coverage)
    ("OTHER_PACKAGE_TYPE", 0.18, ("15", "20", "22", "28", "32", "38", "70"), (12, 180), (18.0, 85.0), (0.04, 0.18), False, False),
)

_DEMAND_BY_FAMILY = {
    family: (quantity, mass, volume)
    for family, _, _, quantity, mass, volume, _, _ in _R35_ALL_FAMILY_CATALOG
}


def replace_commodity_package(commodity: dict[str, Any], family: str) -> None:
    """A replacement unit has its own mass, cube and demand, not the old unit's."""
    quantity, mass, volume = _DEMAND_BY_FAMILY[family]
    if family == "OTHER_PACKAGE_TYPE":
        raise ValueError("A replacement package requires a concrete family")
    commodity.update(
        package_family=family,
        package_material=None,
        package_qualifiers=[],
        type_of_packages=None,
        typical_qty_range=list(quantity),
        unit_gross_kg_range=list(mass),
        unit_cbm_range=list(volume),
    )


_CARRIER_PREFIXES: tuple[str, ...] = (
    "ATLANTIC", "PACIFIC", "NORDIC", "BALTIC", "LEVANT", "AEGEAN", "ADRIATIC", "CASPIAN",
    "MERIDIAN", "HORIZON", "POLARIS", "SOLARIS", "TRIDENT", "COMPASS", "VANGUARD", "VENTURE",
    "CORAL", "EMERALD", "SAPPHIRE", "STERLING", "CROWN", "APEX", "SUMMIT", "HARBOR",
    "RED SEA", "ARABIAN", "GULF", "ORIENT", "EUREKA", "EUROPA", "IBERIAN", "CELTIC",
    "NORTHSTAR", "SOUTHERN", "EASTERN", "WESTERN", "BLUEWATER", "DEEPSEA", "SEAWAY", "OCEANIC",
    "INTERCONTINENTAL", "TRANSGLOBAL", "EUROASIA", "PANPACIFIC", "AMERICANA", "AFRICA", "INDUS", "MALACCA",
    "BOSPHORUS", "DANUBE", "RHINE", "THAMES", "ALPS", "ANDES", "ATLAS", "ORION",
)
_CARRIER_CORES_LINER: tuple[str, ...] = (
    "CONTAINER LINE", "OCEAN LINES", "SHIPPING LINES", "MARITIME LINES", "NAVIGATION CO.",
    "CONTAINER SHIPPING", "SEALINES", "CARGO LINE", "EXPRESS LINE", "MARINE TRANSPORT",
)
_CARRIER_CORES_REGIONAL: tuple[str, ...] = (
    "FEEDER LINE", "COASTAL SHIPPING", "REGIONAL CONTAINER LINE", "SHORTSEA LINES",
    "MARITIME EXPRESS", "SEA CARRIERS", "MEDITERRANEAN LINE", "GULF SHIPPING",
)
_CARRIER_CORES_FWD: tuple[str, ...] = (
    "GLOBAL LOGISTICS", "FREIGHT FORWARDING", "INTERMODAL LOGISTICS", "CARGO SERVICES",
    "SUPPLY CHAIN SOLUTIONS", "INTERNATIONAL FREIGHT", "MULTIMODAL TRANSPORT", "FORWARDING SYSTEMS",
)
_CARRIER_CORES_NVOCC: tuple[str, ...] = (
    "CONTAINERS", "NVOCC LINES", "OCEAN CONSOLIDATORS", "BOX LINE",
    "SEAFREIGHT NETWORK", "WORLDWIDE LINES", "CARGO CONSOLIDATION", "MARITIME AGENCY",
)
_CARRIER_LEGAL_TAILS: tuple[str, ...] = (
    "LTD.", "LIMITED", "S.A.", "GMBH", "B.V.", "PTE. LTD.", "INC.", "LLC", "CO., LTD.", "S.R.L.", "A/S", "AB", "",
)
_CARRIER_HUB_CC: tuple[str, ...] = (
    "NL", "DE", "GB", "SG", "HK", "AE", "FR", "IT", "ES", "BE", "DK", "NO", "SE", "GR", "TR",
    "JP", "KR", "TW", "CN", "US", "MY", "IN", "SA", "AU",
)

# 48 modular authentic maritime legal clauses (procedurally composed into unique T&C sheets!)
_MODULAR_LEGAL_CLAUSES: tuple[tuple[str, str], ...] = (
    ("1. DEFINITIONS", 'In this Bill of Lading, "Carrier" means the party on whose behalf this document has been signed, "Merchant" includes the Shipper, Consignee, Holder, Receiver, and Owner of the Goods, and "Vessel" includes any substituted or feeder vessel.'),
    ("2. CLAUSE PARAMOUNT", "This Bill of Lading shall have effect subject to the Hague-Visby Rules as enacted in the country of shipment, or where compulsory, the U.S. Carriage of Goods by Sea Act (COGSA)."),
    ("3. CARRIER'S TARIFF", "The terms and conditions of the Carrier's applicable Tariff are incorporated herein. Copies of relevant provisions are obtainable from the Carrier or its agents upon request."),
    ("4. SUB-CONTRACTING & HIMALAYA", "The Carrier shall be entitled to sub-contract on any terms whatsoever the whole or any part of the carriage, loading, unloading, storing, warehousing, and handling of the Goods."),
    ("5. CARRIER'S RESPONSIBILITY (PORT-TO-PORT)", "Where the carriage is Port-to-Port, the liability of the Carrier for loss of or damage to the Goods occurring between loading onto and discharge from the Vessel shall be determined by the Hague-Visby Rules."),
    ("6. COMBINED TRANSPORT LIABILITY", "Where the carriage is Combined Transport, the Carrier undertakes to perform or procure performance of the carriage from the Place of Receipt to the Place of Delivery subject to the limits herein."),
    ("7. LIMITATION OF LIABILITY", "Save as otherwise provided by compulsory law, the Carrier shall in no event be liable for loss or damage exceeding 666.67 SDR per package or unit or 2 SDR per kilogram of gross weight, whichever is higher."),
    ("8. NOTICE OF CLAIM & TIME BAR", "Unless notice of loss or damage be given in writing to the Carrier at the Port of Discharge before or at removal of the Goods, such removal shall be prima facie evidence of delivery in good order. Suit must be brought within one year."),
    ("9. SHIPPER-PACKED CONTAINERS", "If a container has not been packed by or on behalf of the Carrier, the Carrier shall not be liable for loss of or damage to the contents caused by improper stuffing, stowage, lashing, or unsuitability of the container."),
    ("10. INSPECTION OF GOODS", "The Carrier or any person authorized by the Carrier shall be entitled, but under no obligation, to open any container or package at any time and to inspect, weigh, and measure the Goods."),
    ("11. CARRIAGE AFFECTED BY CONDITION OF GOODS", "If it appears at any time that the Goods cannot safely or properly be carried further, the Carrier may without notice abandon the carriage or store the Goods ashore or afloat at the Merchant's sole risk and expense."),
    ("12. DESCRIPTION OF GOODS", "This Bill of Lading shall be prima facie evidence of receipt by the Carrier of the total number of containers or packages stated on the face hereof. No representation is made as to weight, contents, measure, quality, or value."),
    ("13. MERCHANT'S WARRANTY", "The Merchant warrants that the particulars relating to the Goods, including marks, number, quantity, weight, HS code, and packaging, have been checked and are complete and accurate."),
    ("14. DANGEROUS & HAZARDOUS GOODS", "No Goods which are or may become dangerous, inflammable, radioactive, or damaging shall be tendered to the Carrier without prior written consent and full IMDG Code declaration, marking, and placarding."),
    ("15. PERISHABLE & TEMPERATURE-CONTROLLED CARGO", "The Merchant undertakes not to tender for transportation any Goods requiring refrigeration or ventilation without prior written notice of their nature and exact carrying temperature setting."),
    ("16. FREIGHT, CHARGES & LIEN", "Full freight shall be deemed completely earned on receipt of the Goods by the Carrier and shall be paid and non-returnable in any event, vessel and/or Goods lost or not lost. The Carrier shall have a lien on the Goods for all sums due."),
    ("17. METHODS AND ROUTES OF CARRIAGE", "The Carrier may at any time and without notice to the Merchant use any means of transport or storage, transfer the Goods from one conveyance to another, transship, or proceed by any route in its discretion."),
    ("18. MATTERS AFFECTING PERFORMANCE", "If at any time the carriage is or is likely to be affected by any hindrance, risk, delay, war, strike, port congestion, epidemic, or government directive, the Carrier may discharge the Goods at any safe port."),
    ("19. DECK CARGO & LIVESTOCK", "Goods of any description whether containerized or not may be stowed on or under deck without notice to the Merchant, and such stowage shall not be a deviation."),
    ("20. NOTIFICATION & DELIVERY", "Any mention herein of parties to be notified of arrival of the Goods is solely for information of the Carrier, and failure to give such notification shall not involve the Carrier in any liability."),
    ("21. DEMURRAGE & DETENTION", "The Merchant shall take delivery of the Goods within the free time provided in the Carrier's applicable Tariff. Failing timely return of empty equipment clean and undamaged, detention and cleaning charges shall accrue."),
    ("22. BOTH-TO-BLAME COLLISION CLAUSE", "The Both-to-Blame Collision Clause published by BIMCO is hereby incorporated into this Bill of Lading and forms an integral part of the contract of carriage."),
    ("23. GENERAL AVERAGE & SALVAGE", "General Average shall be adjusted, stated, and settled at any port or place at the Carrier's option according to the York-Antwerp Rules 1994 or any subsequent modification thereof."),
    ("24. NEW JASON CLAUSE", "In the event of accident, danger, damage, or disaster before or after commencement of the voyage resulting from any cause whatsoever, the Goods and Merchant shall contribute with the Carrier in General Average."),
    ("25. WEIGHT DECLARATION AND MISDECLARATION", "The Shipper warrants the accuracy of declared gross and net cargo weights of every packed container prior to vessel cut-off. All weighing costs, fines, and delays arising from weight misdeclaration are for Merchant's account."),
    ("26. CUSTOMS & REGULATORY COMPLIANCE", "The Merchant shall comply with all regulations and requirements of customs, port, and other authorities, including advance manifest filings (MPCI/ENS/AMS), and shall bear all duties, taxes, fines, and penalties."),
    ("27. SURRENDER OF ORIGINAL BILLS", "Where this document is issued as a negotiable Bill of Lading, one original properly endorsed must be surrendered in exchange for the Goods or Delivery Order, whereupon the others shall stand void."),
    ("28. SEA WAYBILL & EXPRESS RELEASE", "Where issued as a non-negotiable Sea Waybill, delivery shall be made to the named Consignee upon production of reasonable proof of identity without surrender of an original document."),
    ("29. ELECTRONIC DATA INTERCHANGE", "The Merchant consents to the transmission of manifest and shipping data electronically to customs authorities, terminal operators, and delivery agents as required for lawful discharge."),
    ("30. LAW & JURISDICTION", "Except as otherwise provided specifically herein, any claim or dispute arising under or in connection with this Bill of Lading shall be governed by English law and determined by the High Court of Justice in London."),
    ("31. SEPARABILITY & VARIATION", "No servant or agent of the Carrier shall have power to waive or vary any terms of this Bill of Lading unless such waiver or variation is in writing and specifically authorized by an officer of the Carrier."),
    ("32. HEAVY LIFT & OUT-OF-GAUGE CARGO", "All out-of-gauge, breakbulk, and heavy-lift parcels are accepted solely on the condition that proper lifting lugs, center-of-gravity markings, and lashing points are certified by the Shipper."),
    ("33. CONTAINER CLEANLINESS & RETURN", "Upon unstuffing at destination, the Consignee is obligated to sweep, wash, and remove all dunnage, labels, and placards prior to returning empty equipment to the Carrier's designated depot."),
    ("34. FORCE MAJEURE & CYBER EVENTS", "The Carrier shall not be responsible for delay or failure to perform caused by Act of God, cyber intrusion, port authority closure, extreme weather, piracy, or quarantine restrictions."),
    ("35. CONSOLIDATION & HOUSE B/L TERMS", "Where Goods are consolidated with cargo of other shippers in an LCL container, the Carrier reserves the right to unpack at a Container Freight Station and release individual lots against proper delivery orders."),
    ("36. SANCTIONS & EXPORT CONTROL", "The Merchant warrants that neither the Goods nor any party to the transaction is subject to United Nations, European Union, United Kingdom, or United States trade sanctions or embargoes."),
    ("37. REEFER TEMPERATURE TOLERANCE", "The term apparent good order and condition when used with reference to Goods requiring refrigeration does not mean that the Goods were verified by the Carrier as being at the designated carrying temperature upon receipt."),
    ("38. HAZARDOUS CARGO INDEMNITY", "The Merchant shall indemnify and hold harmless the Carrier against all loss, damage, expense, fines, or delay arising from undisclosed, misdeclared, or improperly packed dangerous or polluting cargo."),
    ("39. SEAL INTEGRITY & TAMPERING", "Where a container is delivered by the Carrier with its original high-security bolt seal intact, such delivery shall constitute full and complete performance of the Carrier's obligations under this contract."),
    ("40. CONTAINER WEIGHT DISTRIBUTION", "The Shipper warrants that cargo weight is evenly distributed across the container floor in accordance with CTU Code guidelines and does not exceed maximum CSC safety approval plate payload limits."),
    ("41. UNCLAIMED CARGO & ABANDONMENT", "If the Merchant fails to take delivery within thirty days after discharge, the Carrier may without further notice unpack, warehouse, sell by public auction, or destroy the Goods at the Merchant's sole risk and cost."),
    ("42. FEEDER & TRANSSHIPMENT LIBERTY", "The Carrier shall be at liberty to carry the Goods on any feeder vessel, barge, rail, or road conveyance and to transship at any intermediate hub port whether or not named on the face hereof."),
    ("43. AUTHORITY OF FORWARDING AGENT", "Any Freight Forwarder or booking agent acting on behalf of the Shipper or Consignee warrants full legal authority to bind the Merchant to all terms, limitations, and freight obligations of this contract."),
    ("44. WOOD PACKAGING & PHYTOSANITARY COMPLIANCE", "All solid wood dunnage, pallets, and crates tendered for international carriage must comply with ISPM-15 heat treatment and marking standards. Quarantine rejection or fumigation costs remain for Merchant's account."),
    ("45. CURRENCY & EXCHANGE RATE", "All freight and surcharges stated in United States Dollars or Euros shall be payable in the invoice currency or, at the Carrier's option, in local destination currency at the highest bank selling rate prevailing on arrival."),
    ("46. GENERAL LIEN EXTENSION", "The Carrier's contractual lien shall extend not only to freight, deadfreight, demurrage, and general average due under this shipment, but also to any previously unsatisfied freight balances owed by the Merchant."),
    ("47. ELECTRONIC BILL & DATA PROTECTION", "Where issued electronically, authenticated digital records transmitted via approved trade platforms shall enjoy the same contractual force as paper originals, subject to applicable maritime privacy regulations."),
    ("48. EMERGENCY RESPONSE & POLLUTION", "In the event of leakage, spillage, or marine pollution risk during transit, the Carrier is authorized to engage specialized salvage and remediation contractors at the exclusive risk and expense of the Merchant."),
)

# 92 authentic ocean freight & maritime surcharge items (eliminating 40-item verbatim memorization across 10k docs)
PROCEDURAL_FREIGHT_CHARGE_ITEMS: tuple[dict[str, str], ...] = (
    {"description": "BASIC OCEAN FREIGHT", "basis": "CNTR"},
    {"description": "OCEAN FREIGHT (FCL)", "basis": "CNTR"},
    {"description": "OCEAN FREIGHT (LCL)", "basis": "W/M"},
    {"description": "SEAFREIGHT BASE RATE", "basis": "TEU"},
    {"description": "PORT-TO-PORT OCEAN FREIGHT", "basis": "CNTR"},
    {"description": "COMBINED TRANSPORT FREIGHT", "basis": "CNTR"},
    {"description": "BUNKER ADJUSTMENT FACTOR (BAF)", "basis": "TEU"},
    {"description": "LOW SULPHUR FUEL SURCHARGE (LSS)", "basis": "TEU"},
    {"description": "EMERGENCY BUNKER SURCHARGE (EBS)", "basis": "CNTR"},
    {"description": "ENVIRONMENTAL FUEL FEE (EFF)", "basis": "TEU"},
    {"description": "EMISSION CONTROL AREA SURCHARGE (ECA)", "basis": "TEU"},
    {"description": "EU ETS CARBON SURCHARGE", "basis": "TEU"},
    {"description": "FUEL RECOVERY CHARGE (FRC)", "basis": "CNTR"},
    {"description": "CURRENCY ADJUSTMENT FACTOR (CAF)", "basis": "PCT"},
    {"description": "ORIGIN TERMINAL HANDLING CHARGE (OTHC)", "basis": "CNTR"},
    {"description": "DESTINATION TERMINAL HANDLING CHARGE (DTHC)", "basis": "CNTR"},
    {"description": "ORIGIN PORT SECURITY CHARGE (ISPS)", "basis": "CNTR"},
    {"description": "DESTINATION PORT SECURITY FEE (ISPS)", "basis": "CNTR"},
    {"description": "CARRIER SECURITY SURCHARGE (CSS)", "basis": "CNTR"},
    {"description": "BILL OF LADING DOCUMENTATION FEE", "basis": "B/L"},
    {"description": "ORIGIN DOCUMENTATION FEE (ODOC)", "basis": "B/L"},
    {"description": "DESTINATION DOCUMENTATION FEE (DDOC)", "basis": "B/L"},
    {"description": "DELIVERY ORDER ISSUANCE FEE", "basis": "B/L"},
    {"description": "TELEX / EXPRESS RELEASE FEE", "basis": "B/L"},
    {"description": "B/L AMENDMENT & CORRECTION FEE", "basis": "B/L"},
    {"description": "SWITCH BILL OF LADING FEE", "basis": "B/L"},
    {"description": "MANIFEST DATA TRANSMISSION FEE", "basis": "B/L"},
    {"description": "ADVANCE MANIFEST SECURITY FILING (ENS)", "basis": "B/L"},
    {"description": "CUSTOMS ADVANCE FILING FEE (AMS/ACI)", "basis": "B/L"},
    {"description": "MPCI ADVANCE CARGO FILING FEE", "basis": "B/L"},
    {"description": "CARGO MANIFEST VALIDATION FEE", "basis": "B/L"},
    {"description": "HIGH-SECURITY CARRIER SEAL FEE", "basis": "CNTR"},
    {"description": "SOLAS VGM ADMINISTRATION FEE", "basis": "CNTR"},
    {"description": "WEIGHBRIDGE & VGM VERIFICATION FEE", "basis": "CNTR"},
    {"description": "PEAK SEASON SURCHARGE (PSS)", "basis": "TEU"},
    {"description": "GENERAL RATE RESTORATION (GRI)", "basis": "TEU"},
    {"description": "PORT CONGESTION SURCHARGE (PCS)", "basis": "CNTR"},
    {"description": "DESTINATION CONGESTION SURCHARGE", "basis": "CNTR"},
    {"description": "EQUIPMENT IMBALANCE SURCHARGE (EIS)", "basis": "CNTR"},
    {"description": "CONTAINER REPOSITIONING CHARGE", "basis": "CNTR"},
    {"description": "EMPTY EQUIPMENT MAINTENANCE FEE", "basis": "CNTR"},
    {"description": "CONTAINER CLEANING & WASHING FEE", "basis": "CNTR"},
    {"description": "CONTAINER INSPECTION & SURVEY FEE", "basis": "CNTR"},
    {"description": "EQUIPMENT HANDOVER CHARGE", "basis": "CNTR"},
    {"description": "WAR RISK SURCHARGE (WRS)", "basis": "TEU"},
    {"description": "RED SEA CONTINGENCY SURCHARGE", "basis": "TEU"},
    {"description": "GULF OF ADEN TRANSIT SURCHARGE", "basis": "TEU"},
    {"description": "MARITIME CANAL TRANSIT FEE (CTF)", "basis": "TEU"},
    {"description": "PANAMA CANAL TRANSIT SURCHARGE", "basis": "TEU"},
    {"description": "PIRACY RISK SURCHARGE", "basis": "CNTR"},
    {"description": "WINTER NAVIGATION SURCHARGE", "basis": "TEU"},
    {"description": "HEAVY WEIGHT SURCHARGE (HWS)", "basis": "CNTR"},
    {"description": "OVERWEIGHT CONTAINER SURCHARGE", "basis": "CNTR"},
    {"description": "OUT-OF-GAUGE HANDLING SURCHARGE (OOG)", "basis": "CNTR"},
    {"description": "BREAKBULK LASHING & SECURING FEE", "basis": "W/M"},
    {"description": "WHARFAGE & PORT DUES (ORIGIN)", "basis": "CNTR"},
    {"description": "WHARFAGE & PORT DUES (DESTINATION)", "basis": "CNTR"},
    {"description": "GATE-IN TERMINAL LIFT-ON CHARGE", "basis": "CNTR"},
    {"description": "GATE-OUT TERMINAL LIFT-OFF CHARGE", "basis": "CNTR"},
    {"description": "CHASSIS USAGE SURCHARGE", "basis": "CNTR"},
    {"description": "ORIGIN INLAND HAULAGE (IHO)", "basis": "CNTR"},
    {"description": "DESTINATION INLAND HAULAGE (IHD)", "basis": "CNTR"},
    {"description": "INTERMODAL RAIL TRANSFER FEE", "basis": "CNTR"},
    {"description": "BARGE FEEDER TRANSFER CHARGE", "basis": "CNTR"},
    {"description": "TRANSSHIPMENT HUB HANDLING FEE", "basis": "CNTR"},
    {"description": "CFS ORIGIN STUFFING & TALLY FEE", "basis": "W/M"},
    {"description": "CFS DESTINATION DECONSOLIDATION FEE", "basis": "W/M"},
    {"description": "WAREHOUSE HANDLING & STRIPPING FEE", "basis": "W/M"},
    {"description": "EXPORT CUSTOMS CLEARANCE FEE", "basis": "B/L"},
    {"description": "IMPORT CUSTOMS BROKERAGE FEE", "basis": "B/L"},
    {"description": "CUSTOMS EXAMINATION ATTENDANCE FEE", "basis": "CNTR"},
    {"description": "PORT INFRASTRUCTURE & TOLL FEE", "basis": "CNTR"},
    {"description": "TERMINAL GATE APPOINTMENT FEE", "basis": "CNTR"},
    {"description": "REEFER MONITORING & ELECTRICITY FEE", "basis": "CNTR"},
    {"description": "REEFER PRE-TRIP INSPECTION (PTI) FEE", "basis": "CNTR"},
    {"description": "COLD CHAIN PLUG-IN SURCHARGE", "basis": "CNTR"},
    {"description": "HAZARDOUS CARGO SURCHARGE (IMO/DG)", "basis": "CNTR"},
    {"description": "DG DOCUMENT VERIFICATION FEE", "basis": "B/L"},
    {"description": "IMO PLACARDING & COMPLIANCE FEE", "basis": "CNTR"},
    {"description": "FUMIGATION & PHYTOSANITARY FEE", "basis": "CNTR"},
    {"description": "CARRIER AGENCY COMMISSION FEE", "basis": "B/L"},
    {"description": "IMPORT SERVICE CHARGE (ISC)", "basis": "B/L"},
    {"description": "EXPORT SERVICE CHARGE (ESC)", "basis": "B/L"},
    {"description": "ADMINISTRATION & COMMUNICATION FEE", "basis": "B/L"},
    {"description": "ELECTRONIC DATA INTERCHANGE (EDI) FEE", "basis": "B/L"},
    {"description": "PORT AUTHORITY STATISTICAL LEVY", "basis": "CNTR"},
    {"description": "PILOTAGE & BERTH DUES SURCHARGE", "basis": "TEU"},
    {"description": "EQUIPMENT DETENTION DEPOSIT", "basis": "CNTR"},
    {"description": "PORT DEMURRAGE PROVISION", "basis": "CNTR"},
    {"description": "LOCAL DESTINATION HANDLING SURCHARGE", "basis": "CNTR"},
    {"description": "FREIGHT COLLECTION COMMISSION", "basis": "PCT"},
    {"description": "CARGO INSURANCE ADMINISTRATION", "basis": "B/L"},
)

# 28 authentic non-handling maritime operational/regulatory remarks (ZERO physical handling overlap!)
PROCEDURAL_NEGATIVE_CARGO_CLAUSES: tuple[str, ...] = (
    "ALL EXPENSES OF DISCHARGING INCLUDING RETURNING EMPTY CONTAINER TO DEPOT FOR RECEIVER'S ACCOUNT.",
    "MERCHANT RESPONSIBLE FOR ACCURACY OF DECLARED GROSS WEIGHT AND CONTAINER TARE PRIOR TO LOADING.",
    "WOODEN PACKAGING MATERIAL: NOT APPLICABLE (NON-WOOD PACKAGING CERTIFIED BY SHIPPER).",
    "FREE TIME AT DESTINATION PORT: 7 CALENDAR DAYS COMBINED DEMURRAGE AND DETENTION.",
    "14 DAYS FREE DETENTION GRANTED AT DESTINATION FROM DISCHARGE DATE PER SERVICE CONTRACT.",
    "CONTAINER TO BE RETURNED CLEAN, SWEPT, AND FREE OF DUNNAGE TO DESIGNATED CARRIER DEPOT.",
    "ALL LOCAL DESTINATION PORT CHARGES, TERMINAL HANDLING, AND CUSTOMS DUTIES FOR CONSIGNEE ACCOUNT.",
    "CARRIER ACCEPTS NO RESPONSIBILITY FOR WEIGHT, QUANTITY, OR CONTENTS OF SHIPPER-SEALED EQUIPMENT.",
    "CUSTOMS CLEARANCE, IMPORT PERMITS, AND ADVANCE MANIFEST COMPLIANCE SOLELY FOR MERCHANT'S ACCOUNT.",
    "FREIGHT AND APPLICABLE SURCHARGES PAYABLE PRIOR TO RELEASE OF DELIVERY ORDER AT DESTINATION.",
    "PARTIAL DELIVERY NOT PERMITTED WITHOUT PRIOR WRITTEN AUTHORIZATION FROM CARRIER HEAD OFFICE.",
    "CONSIGNEE RESPONSIBLE FOR TIMELY PICKUP WITHIN FREE STORAGE PERIOD AT DISCHARGE TERMINAL.",
    "CARRIER SHALL NOT BE LIABLE FOR DELAY CAUSED BY PORT CONGESTION, CUSTOMS HOLD, OR INSPECTION.",
    "INVOICING CURRENCY CONVERSION SHALL APPLY AT CARRIER'S PUBLISHED BANK EXCHANGE RATE UPON ARRIVAL.",
    "DEMURRAGE AND EQUIPMENT DETENTION ACCRUE AUTOMATICALLY UPON EXPIRY OF GRANTED FREE DAYS.",
    "SHIPPER CONFIRMS FULL COMPLIANCE WITH EXPORT CONTROL AND INTERNATIONAL SANCTIONS REGULATIONS.",
    "ANY FINES OR PENALTIES ARISING FROM INCORRECT HS CODE OR DECLARATION ARE FOR MERCHANT ACCOUNT.",
    "EMPTY CONTAINER MUST BE DE-PLACARDED AND WASHED PRIOR TO GATE-IN AT DESTINATION DEPOT.",
    "SUBJECT TO CARRIER STANDARD TERMS AND CONDITIONS OF CARRIAGE PUBLISHED ON CARRIER WEBSITE.",
    "MERCHANT TO INDEMNIFY CARRIER FOR ANY OVERWEIGHT ROAD HAULAGE PENALTIES AT DESTINATION.",
    "NO REPRESENTATION MADE BY CARRIER AS TO COMMERCIAL VALUE OR GRADE OF DECLARED COMMODITY.",
    "CARGO RELEASE SUBJECT TO PRESENTATION OF VALID DELIVERY ORDER AND SETTLEMENT OF LOCAL CHARGES.",
    "DESTINATION TERMINAL STORAGE CHARGES APPLY DIRECTLY BETWEEN PORT AUTHORITY AND RECEIVER.",
    "CARRIER RESERVES THE RIGHT TO TRANSSHIP OR SUBSTITUTE VESSEL WITHOUT PRIOR NOTICE TO MERCHANT.",
    "SOLAS VERIFIED GROSS MASS SUBMITTED ELECTRONICALLY PRIOR TO PORT GATE CUT-OFF.",
    "ISPM-15 FUMIGATION CERTIFICATE HELD BY SHIPPER WHERE SOLID TIMBER PALLETS ARE UTILIZED.",
    "SHIPMENT SUBJECT TO ADVANCE MANIFEST FILING REQUIREMENTS AT PORT OF DISCHARGE.",
    "ALL BANKING, TRANSFER, AND COLLECTION CHARGES SHALL BE BORNE EXCLUSIVELY BY THE REMITTING PARTY.",
)

_WITNESS_OPENINGS: tuple[str, ...] = (
    "RECEIVED by the Carrier from the Shipper in apparent good order and condition unless otherwise noted herein,",
    "SHIPPED on board or received for carriage by the Carrier in apparent good order and condition,",
    "RECEIVED FOR SHIPMENT in apparent good order and condition unless otherwise stated on the face hereof,",
    "THE CARRIER ACKNOWLEDGES RECEIPT of the containers or packages specified herein in apparent good order,",
    "RECEIVED in external apparent good order and condition for ocean or combined transportation,",
    "TAKEN IN CHARGE by the Carrier from the Shipper in apparent good order and condition,",
    "ACCEPTED FOR CARRIAGE by the Carrier in apparent good order and external condition unless otherwise endorsed,",
    "SHIPPED IN APPARENT GOOD ORDER AND CONDITION by the Shipper on board the vessel named herein,",
    "RECEIVED BY THE CARRIER for shipment from the Place of Receipt or Port of Loading named herein,",
    "GOODS OR PACKAGES RECEIVED in apparent external good order and condition for carriage hereunder,",
)
_WITNESS_SCOPES: tuple[str, ...] = (
    "to be transported to the Port of Discharge or Place of Delivery subject to all terms and conditions of this contract.",
    "for carriage to the named destination under the Carrier's standard terms, liberties, and conditions of carriage.",
    "to be carried and delivered subject to all stipulations, exceptions, and conditions printed on both sides hereof.",
    "subject to the Hague-Visby Rules, applicable compulsory maritime legislation, and the reverse side clauses hereof.",
    "to be conveyed by the named vessel or any substitute feeder conveyance to the stated discharge port.",
    "subject to all terms, liberties, and limitations of liability incorporated herein on the reverse side hereof.",
    "for Port-to-Port or Combined Transport carriage in accordance with the contract terms evidenced hereby.",
    "to be delivered at the destination named herein upon payment of all freight and charges due under this contract.",
)
_WITNESS_REGIMES: tuple[str, ...] = (
    "In accepting this transport document, the Merchant expressly agrees to be bound by all terms and exceptions herein.",
    "Weight, measure, quality, quantity, condition, contents, and value are as declared by the Shipper and unknown to the Carrier.",
    "All terms and conditions of carriage are incorporated herein and available upon request from any Carrier office.",
    "Freight and charges shall be deemed fully earned upon receipt of the Goods and payable ship and/or goods lost or not lost.",
    "The Merchant warrants the accuracy of all furnished particulars, weights, HS codes, and customs manifest filings.",
    "Any claim or dispute arising hereunder shall be governed by the law and jurisdiction provisions incorporated herein.",
)
_WITNESS_ENDINGS_BL: tuple[str, ...] = (
    "IN WITNESS WHEREOF the Master or duly authorized Agent has signed {orig_phrase}, one of which being accomplished, the others to stand void.",
    "IN WITNESS WHEREOF the Carrier or its Agent has executed {orig_phrase}, all of the same tenor and date; upon surrender of one original, the others shall become void.",
    "EXECUTED by or on behalf of the Carrier in {orig_phrase}; surrender of one duly endorsed original is required for cargo release, whereupon the remaining originals stand void.",
    "SIGNED on behalf of the Carrier in {orig_phrase} of like tenor and date, one being accomplished, the others to stand void.",
    "IN TESTIMONY WHEREOF the Carrier has issued {orig_phrase}; delivery shall be made against surrender of one properly endorsed original.",
    "ISSUED BY THE CARRIER in {orig_phrase}, all of equal tenor; once one original is surrendered for Delivery Order, the others are void.",
    "WITNESSED AND SIGNED by the authorized Agent for the Carrier in {orig_phrase}; one original being accomplished, all others stand void.",
    "ATTESTED by the Carrier's Agent in {orig_phrase} of identical tenor and date; surrender of one original accomplishes this Bill of Lading.",
)
_WITNESS_ENDINGS_SW_ZERO: tuple[str, ...] = (
    "Issued as a non-negotiable Sea Waybill with zero originals; delivery shall be made to the named Consignee upon verification of identity without surrender of an original.",
    "This non-negotiable Sea Waybill is issued with zero originals (express release); presentation of an original document is not required for destination release.",
    "Issued without originals under non-negotiable Sea Waybill express release terms; cargo shall be released to the named Consignee upon proper identification.",
    "As a non-negotiable Sea Waybill with zero originals issued, title is not transferable by endorsement and delivery is authorized directly to the named Consignee.",
    "Non-negotiable Sea Waybill issued with zero originals; surrender of hard-copy documents is waived and cargo release follows verification of the Consignee.",
    "Issued as an express release non-negotiable Sea Waybill with zero originals; the Carrier shall deliver the Goods to the named Consignee without document surrender.",
    "Zero originals have been issued under this non-negotiable Sea Waybill; destination release requires only Consignee identification and settlement of charges.",
    "This transport document operates as a non-negotiable Sea Waybill with zero originals; delivery to the named Consignee discharges the Carrier completely.",
)
_WITNESS_ENDINGS_SW_OMIT: tuple[str, ...] = (
    "Issued as a non-negotiable Sea Waybill; delivery shall be granted to the named Consignee upon reasonable proof of identity.",
    "This non-negotiable Sea Waybill is not a document of title; cargo release at destination is authorized directly to the named Consignee.",
    "Operates as a non-negotiable Sea Waybill under the Carrier's Waybill Conditions; delivery to the named Consignee discharges the Carrier's obligations.",
    "Non-negotiable Sea Waybill: delivery shall be effected to the named Consignee upon identification and settlement of applicable local charges.",
    "Subject to the Carrier's standard non-negotiable Sea Waybill terms; cargo shall be delivered exclusively to the Consignee named on the face hereof.",
    "Issued under non-negotiable express release Sea Waybill rules; the named Consignee may collect the Goods upon verifying identity with the destination agent.",
    "This Sea Waybill is non-negotiable and confers delivery rights solely upon the named Consignee upon proper identification at destination.",
    "Delivery under this non-negotiable Sea Waybill shall be made to the named Consignee in accordance with local port and customs procedures.",
)
_WITNESS_ENDINGS_EXPRESS_ZERO: tuple[str, ...] = (
    "Issued as a non-negotiable express release document with zero originals; cargo shall be delivered to the named Consignee upon verification without surrender.",
    "Zero originals issued under non-negotiable express release terms; delivery to the named Consignee is authorized upon identification and payment of charges.",
    "Non-negotiable transport document issued with zero originals; destination release is authorized directly to the named Consignee upon proof of identity.",
    "Issued with zero originals (telex / express release) on a non-negotiable basis; delivery shall be made directly to the named Consignee.",
    "This non-negotiable express release receipt carries zero originals; the destination agent shall release the cargo to the named Consignee upon verification.",
    "Executed as a non-negotiable release with zero originals; no physical document surrender is required to obtain the Delivery Order.",
)

_PARTICULARS_OPENINGS: tuple[str, ...] = (
    "ABOVE PARTICULARS AS DECLARED BY SHIPPER.",
    "PARTICULARS FURNISHED BY SHIPPER.",
    "PARTICULARS SUPPLIED BY THE SHIPPER AND NOT VERIFIED BY THE CARRIER.",
    "ALL PARTICULARS ABOVE ARE AS FURNISHED BY THE SHIPPER.",
    "THE ABOVE DETAILS HAVE BEEN SUPPLIED BY THE SHIPPER.",
    "SHIPPER'S LOAD, STOW, COUNT AND WEIGHT AS DECLARED BY MERCHANT.",
    "PARTICULARS FURNISHED BY SHIPPER - NOT VERIFIED BY CARRIER.",
    "STATEMENTS ABOVE ARE SUPPLIED SOLELY BY THE SHIPPER.",
    "PARTICULARS PROVIDED BY SHIPPER FOR CUSTOMS AND MANIFEST PURPOSES.",
    "DESCRIPTION OF PACKAGES AND GOODS AS FURNISHED BY SHIPPER.",
)
_PARTICULARS_UNKNOWNS: tuple[str, ...] = (
    "Weight, measure, quality, quantity, condition, contents, and value are unknown to the Carrier.",
    "Quantity, gross weight, measurement, condition, quality, and commercial value are unknown to Carrier.",
    "Carrier makes no representation as to weight, measurement, contents, grade, quality, or value of the Goods.",
    "Actual contents, weight, volume, marks, and value have not been checked by and remain unknown to the Carrier.",
    "Weight, volume, packing condition, number of inner units, and contents are said to be as stated and unknown to Carrier.",
    "Neither the Carrier nor its agents have verified the declared weight, measurement, contents, or value.",
    "Contents, weight, measurement, and commercial quality of shipper-packed units are unknown to Carrier.",
    "The Carrier accepts no liability for discrepancies in declared weight, measure, count, or contents.",
)
# Particulars are printed on every form. The witness owns document release terms.
_PARTICULARS_TAILS: tuple[str, ...] = (
    "The Merchant warrants that all furnished particulars, weights, HS codes, and customs manifest filings are accurate.",
    "Received by the Carrier from the Shipper in apparent good order and condition unless otherwise noted herein.",
    "The Terms and Conditions of this transport document are available on request at Carrier's offices or website.",
    "Subject to the terms and conditions of the Carrier's applicable tariff, including Hague-Visby Rules where applicable.",
    "Freight and charges payable in accordance with the booking contract; Carrier retains a lien on the Goods for sums due.",
    "Shipper is responsible for accurate declaration of cargo weight, packing, and compliance with port customs rules.",
    "All local terminal handling, storage, demurrage, and container return charges at discharge port are for Receiver's account.",
    "Delivery of sealed container(s) in apparent external good order constitutes full performance of the contract of carriage.",
)


def compose_witness_clause(
    rng: random.Random,
    *,
    doc_type: str,
    neg: str,
    num_orig: int | None,
    bare_waybill: bool = False,
    has_containers: bool = True,
) -> str:
    """Procedurally compose a unique, strictly coherent maritime witness/receipt clause (>3,800 variants)."""
    openings = (
        _WITNESS_OPENINGS
        if has_containers
        else tuple(op for op in _WITNESS_OPENINGS if "container" not in op.lower())
    )
    opening = rng.choice(openings or _WITNESS_OPENINGS)
    scope = rng.choice(_WITNESS_SCOPES)
    regime = rng.choice(_WITNESS_REGIMES) if rng.random() < 0.55 else ""
    if doc_type == "SEA_WAYBILL":
        ending = rng.choice(_WITNESS_ENDINGS_SW_ZERO if num_orig == 0 else _WITNESS_ENDINGS_SW_OMIT)
        if bare_waybill:
            ending = re.sub(r"\bSea\s+Waybill\b", "Waybill", ending)
            ending = re.sub(r"\bSEA\s+WAYBILL\b", "WAYBILL", ending)
    elif num_orig == 0 and neg != "negotiable":
        ending = rng.choice(_WITNESS_ENDINGS_EXPRESS_ZERO)
    else:
        num_words = {1: "ONE (1) ORIGINAL BILL OF LADING", 2: "TWO (2) ORIGINAL BILLS OF LADING", 3: "THREE (3) ORIGINAL BILLS OF LADING", 4: "FOUR (4) ORIGINAL BILLS OF LADING", 5: "FIVE (5) ORIGINAL BILLS OF LADING"}
        if isinstance(num_orig, int) and num_orig in num_words:
            orig_phrase = num_words[num_orig]
        else:
            orig_phrase = rng.choice(
                (
                    "THE STATED NUMBER OF ORIGINAL BILLS OF LADING",
                    "THE NUMBER OF ORIGINAL BILLS OF LADING STATED HEREIN",
                    "THE ORIGINAL BILLS OF LADING INDICATED ON THE FACE HEREOF",
                )
            )
        ending = rng.choice(_WITNESS_ENDINGS_BL).format(orig_phrase=orig_phrase)
    parts = [f"{opening} {scope}"]
    if regime:
        parts.append(regime)
    parts.append(ending)
    return " ".join(parts)


def compose_particulars_disclaimer(rng: random.Random, *, has_containers: bool = True) -> str:
    """Procedurally compose a unique shipper-particulars / weight-unknown disclaimer (>640 variants)."""
    tails = (
        _PARTICULARS_TAILS
        if has_containers
        else tuple(t for t in _PARTICULARS_TAILS if "container" not in t.lower())
    )
    return f"{rng.choice(_PARTICULARS_OPENINGS)} {rng.choice(_PARTICULARS_UNKNOWNS)} {rng.choice(tails or _PARTICULARS_TAILS)}"


def sample_modular_legal_clauses(
    rng: random.Random,
    *,
    count: int = 12,
    is_waybill: bool = False,
    is_negotiable: bool = True,
    bare_waybill: bool = False,
    has_containers: bool = True,
) -> list[dict[str, str]]:
    """Compose a unique subset of authentic maritime T&C clauses for legal/rider pages."""
    pool = [
        item
        for item in _MODULAR_LEGAL_CLAUSES
        if not ((is_waybill or not is_negotiable) and item[0].startswith("27."))
        and not (not is_waybill and item[0].startswith("28."))
        and (
            has_containers
            or (
                "container" not in item[0].lower()
                and "container" not in item[1].lower()
                and "empty equipment" not in item[1].lower()
                and "bolt seal" not in item[1].lower()
            )
        )
    ]
    k = min(max(4, count), len(pool))
    chosen = rng.sample(pool, k=k)
    chosen.sort(key=lambda item: int(item[0].split(".", 1)[0]))
    out: list[dict[str, str]] = []
    for h, b in chosen:
        if bare_waybill:
            h = re.sub(r"\bSEA\s+WAYBILL\b", "WAYBILL", re.sub(r"\bSea\s+Waybill\b", "Waybill", h))
            b = re.sub(r"\bSEA\s+WAYBILL\b", "WAYBILL", re.sub(r"\bSea\s+Waybill\b", "Waybill", b))
        out.append({"heading": h, "body": b})
    return out


def sample_open_vocab_carrier(
    carrier_tier: str,
    rng: random.Random,
    *,
    cities_by_cc: Mapping[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Procedurally generate an authentic open-vocabulary ocean carrier or NVOCC (>10^5 combos)."""
    cities = cities_by_cc if cities_by_cc is not None else load_geonames_cities()
    pref = rng.choice(_CARRIER_PREFIXES)
    if carrier_tier == "major_liner":
        core = rng.choice(_CARRIER_CORES_LINER)
    elif carrier_tier == "regional_liner":
        core = rng.choice(_CARRIER_CORES_REGIONAL)
    elif carrier_tier == "forwarder_hbl":
        core = rng.choice(_CARRIER_CORES_FWD)
    else:
        core = rng.choice(_CARRIER_CORES_NVOCC)
    tail = rng.choice(_CARRIER_LEGAL_TAILS)
    # Occasionally insert a 2nd geographical/directional modifier for richer open-vocab diversity
    if rng.random() < 0.25:
        mid = rng.choice(("STAR", "CREST", "BRIDGE", "LINK", "TRANS", "BLUE", "GLOBAL", "TRADE", "PORT"))
        raw_name = f"{pref} {mid} {core}"
    else:
        raw_name = f"{pref} {core}"
    full_name = f"{raw_name} {tail}".strip() if tail else raw_name
    if rng.random() < 0.14:
        full_name = to_realistic_mixed_case(full_name, mode="title")

    # Derive realistic 4-letter uppercase SCAC, B/L prefix, and ISO 6346 container prefix (ending in U)
    words = [re.sub(r"[^A-Z]", "", w.upper()) for w in raw_name.split() if re.sub(r"[^A-Z]", "", w.upper())]
    letters = "ABCDEFGHJKLMNPQRSTWXYZ"
    if len(words) >= 3:
        scac = (words[0][:2] + words[1][0] + words[2][0])[:4]
    elif len(words) == 2:
        scac = (words[0][:2] + words[1][:2])[:4]
    else:
        scac = (words[0][:4] if words else "MRDN").ljust(4, rng.choice(letters))
    # Mutate 1 char occasionally so SCAC stays diverse even for shared prefixes
    if rng.random() < 0.45:
        scac = scac[:3] + rng.choice(letters)
    scac = re.sub(r"[^A-Z]", "X", scac.upper()).ljust(4, "X")[:4]
    ctr_prefix = scac[:3] + "U"

    hq_cc = rng.choice([c for c in _CARRIER_HUB_CC if c in TRADING_COUNTRY_NAMES])
    hq_cities = cities.get(hq_cc) or ["ROTTERDAM"]
    hq_city = rng.choice(hq_cities[:8])
    return {
        "name": full_name,
        "scac": scac,
        "bl_prefix": scac,
        "ctr_prefix": ctr_prefix,
        "hq_city": hq_city,
        "hq_country": TRADING_COUNTRY_NAMES[hq_cc],
        "carrier_tier": carrier_tier,
    }

_BRAND_STUB_WORDS: tuple[str, ...] = (
    "APEX", "KRONOS", "VALTRON", "NEXA", "ORBIT", "PRIMEX", "SOLARA", "VERDANT",
    "TITAN", "MERIDIAN", "VECTRA", "ALPHACORE", "STRATOS", "ZENON", "LUMINA", "DYNA",
    "POLARIS", "HELIO", "CORVEX", "AEROX", "AQUATEC", "FERROX", "THERMAX", "NOVAC",
)

_COMMERCIAL_SPEC_TAILS: tuple[str, ...] = (
    "INDUSTRIAL GRADE",
    "EXPORT QUALITY",
    "STANDARD SPECIFICATION",
    "ASSORTED SIZES",
    "MODEL SERIES {code}",
    "GRADE {code}",
    "GRADE 99.{pct}% AS PER SPEC",
    "IN 25KG EXPORT BAGS",
    "SERIAL # {ser}",
    "DIN {din} STANDARD",
    "BRAND: {brand}",
    "REF PO {po}",
)

_DISTRICT_SUFFIXES: tuple[str, ...] = (
    "HIGH-TECH DISTRICT", "INDUSTRIAL DISTRICT", "ECONOMIC DEVELOPMENT ZONE",
    "FREE TRADE ZONE", "PORT DISTRICT", "BUSINESS PARK", "TECHNOLOGY PARK",
    "LOGISTICS HUB", "COMMERCIAL QUARTER", "MANUFACTURING ZONE", "SECTOR {sec}",
    "PHASE {ph}", "AREA {ar}",
)


def to_realistic_mixed_case(text: str, *, mode: str = "title") -> str:
    """Convert an ALL-CAPS string to realistic Title/Sentence case while preserving acronyms.

    `mode`:
      - `"title"`: Title Case for form captions, company names, and addresses.
      - `"sentence"`: Sentence case for clauses and narrative descriptions.
    """
    raw = str(text or "")
    if not raw.strip():
        return raw
    if mode == "sentence":
        tokens = re.split(r"(\s+)", raw)
        out: list[str] = []
        sent_start = True
        for tok in tokens:
            if not tok or tok.isspace():
                out.append(tok)
                continue
            stripped = tok.strip("()[]\"',;:-")
            if stripped.upper() in _KEEP_UPPER_WORDS or (
                any(ch.isdigit() for ch in stripped) and any(ch.isalpha() for ch in stripped)
            ):
                out.append(tok.upper())
            else:
                low = tok.lower()
                if sent_start:
                    # Capitalize first alphabetic char
                    out.append(re.sub(r"[a-z]", lambda m: m.group(0).upper(), low, count=1))
                else:
                    out.append(low)
            sent_start = tok.endswith((".", "!", "?", ":"))
        return "".join(out)

    # Title mode (smart acronym & connector preservation)
    tokens = re.split(r"(\s+)", raw)
    out_t: list[str] = []
    first_word = True
    for tok in tokens:
        if not tok or tok.isspace():
            out_t.append(tok)
            continue
        core = tok.strip("()[]\"',;:/-")
        up = core.upper()
        if up in _KEEP_UPPER_WORDS or (len(core) <= 3 and core.isalpha() and up in {"PO", "NO", "ST", "RD", "AV", "BL"}):
            out_t.append(tok.upper())
        elif any(ch.isdigit() for ch in core) and any(ch.isalpha() for ch in core):
            # Preserve alphanumeric codes like M-38, 12/F, A2, 40'HC
            out_t.append(tok.upper())
        elif not first_word and core.lower() in _SMALL_TITLE_WORDS:
            out_t.append(tok.lower())
        else:
            # Capitalize segments split by hyphen/slash
            def _cap_seg(m: re.Match[str]) -> str:
                w = m.group(0)
                if w.upper() in _KEEP_UPPER_WORDS:
                    return w.upper()
                return w[0].upper() + w[1:].lower() if w else w

            out_t.append(re.sub(r"[A-Za-z']+", _cap_seg, tok))
        first_word = False
    return "".join(out_t)


@functools.lru_cache(maxsize=2)
def load_geonames_cities(
    path: str | Path = DEFAULT_GEONAMES_PATH,
) -> dict[str, list[str]]:
    """Load real ASCII world cities (pop >= 40k) grouped by ISO-2 country code."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GeoNames registry not found at {p}")
    by_cc: dict[str, list[tuple[int, str]]] = defaultdict(list)
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            cc = str(row.get("country_code") or "").upper()
            if cc not in TRADING_COUNTRY_NAMES:
                continue
            nm = str(row.get("ascii_name") or "").strip().upper()
            pop = int(row.get("population") or 0)
            if nm and nm.isascii() and pop >= 40000 and 3 <= len(nm) <= 22 and "(" not in nm:
                by_cc[cc].append((pop, nm))
    out: dict[str, list[str]] = {}
    for cc in TRADING_COUNTRY_NAMES:
        ranked = sorted(by_cc.get(cc, ()), key=lambda x: -x[0])
        uniq = list(dict.fromkeys(nm for _, nm in ranked))[:160]
        if not uniq:
            raise RuntimeError(f"No GeoNames cities loaded for country {cc} from {p}")
        out[cc] = uniq
    return out


@functools.lru_cache(maxsize=2)
def load_hs6_commercial_phrases(
    path: str | Path = DEFAULT_HS6_PHRASES_PATH,
) -> list[dict[str, str]]:
    """Load clean standalone UK Global Tariff HS6 commercial commodity descriptions."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"HS6 commercial phrases registry not found at {p}")
    skip_chapters = {"01", "93", "97", "98", "99"}
    skip_hs_prefixes = (
        "030292", "030392", "030571", "160418",  # shark fins
        "050710",  # ivory
        "121130",  # coca leaf
        "121140",  # poppy straw
        "130211",  # opium
        "2612",    # uranium/thorium ores
        "281112",  # hydrogen cyanide
        "281211", "281212", "281213", "281214", "281215", "281216", "281217",  # phosgene & CWC Sch 3 chlorides
        "2844",    # fissile uranium/plutonium/nuclear fuel
        "284510",  # heavy water (deuterium oxide)
        "285310",  # cyanogen chloride (CWC Schedule 3)
        "290381", "290382", "290383", "290392", "290393", "290394",  # Stockholm Convention banned POPs (DDT, HCB, aldrin, chlordane, mirex)
        "290491",  # chloropicrin (CWC Sch 3)
        "290551",  # ethchlorvynol (INN)
        "291431",  # phenylacetone / P2P (UN Table I)
        "291634",  # phenylacetic acid (UN Table I)
        "292021", "292022", "292023", "292024",  # CWC Sch 3 phosphites
        "292112", "292113", "292114",  # CWC Sch 1/2 dialkylaminoethyl chlorides
        "292214", "292216", "292217", "292218",  # dextropropoxyphene & CWC amino-alcohols
        "292231", "292243", "292244",  # methadone / anthranilic acid / tilidine
        "292411", "292423", "292424",  # meprobamate / N-acetylanthranilic / ethinamate
        "292512",  # glutethimide (INN)
        "292630", "292640",  # methadone intermediate / APAAN (UN Table I)
        "293060", "293070",  # CWC Sch 2 diethylaminoethanethiol & thiodiglycol
        "29314", "29315",  # CWC Sch 1/2 organophosphorus nerve-agent precursors
        "293291", "293292", "293293", "293294", "293295",  # safrole/isosafrole/piperonal/MDP2P/THC
        "293332", "293333", "293334", "293335", "293336", "293337",  # piperidine/fentanyls/3-quinuclidinol/ANPP/NPP
        "293341", "293352", "293353", "293355", "293372", "293391",  # controlled narcotics/barbiturates/benzodiazepines
        "293491", "293492",  # aminorex/brotizolam/fentanyl analogues
        "2939",    # opium/cocaine/ephedrine/ergot/lsd alkaloids
        "300341", "300342", "300343", "300441", "300442", "300443",  # ephedrine/pseudoephedrine/norephedrine
        "360100", "360200", "360320", "360330", "360340", "360360",  # propellent powders/explosives/detonators
        "382491", "382492",  # CWC Sch 2 methylphosphonate mixtures
    )
    contraband_re = re.compile(
        r"\b(?:cocaine|ecgonine|heroin|opium|morphine|codeine|fentanyl|methadone|"
        r"amphetamine|metamfetamine|methamphetamine|cannabis|tetrahydrocannabinol|marijuana|hashish|"
        r"lysergic|ergometrine|ephedrine|pseudoephedrine|norephedrine|narcotic|psychotropic|"
        r"barbitur\w*|benzodiazepin\w*|methaqualone|levorphanol|meprobamate|ethinamate|"
        r"ethchlorvynol|glutethimide|dextropropoxyphene|tilidine|clobazam|methyprylon|"
        r"phenylacetone|phenylacetic|phenylacetoacetonitrile|piperidine|quinuclidinol|"
        r"safrole|isosafrole|piperonal|coca\s+leaf|poppy\s+straw|"
        r"plutonium|uranium|thorium|heavy\s+water|phosgene|chloropicrin|thiodiglycol|"
        r"hexachlorobenzene|clofenotane|ddt|aldrin|chlordane|dieldrin|endrin|heptachlor|mirex|toxaphene|"
        r"methylphosphon\w*|cyanogen\s+chloride|cyanide|"
        r"detonator\w*|propellent\s+powder|prepared\s+explosive|ivory|shark\s+fins?)\b",
        re.IGNORECASE,
    )
    bad_prefixes = (
        "other ", "of ", "whether ", "not ", "for ", "containing ", "exceeding ",
        "weighing ", "with ", "without ", "parts of ", "excluding ", "having ",
    )
    out: list[dict[str, str]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            hs6 = str(row.get("hs6") or "").strip()
            phrase = " ".join(str(row.get("phrase") or "").split())
            if len(hs6) != 6 or hs6[:2] in skip_chapters or hs6.startswith(skip_hs_prefixes):
                continue
            if not phrase or not phrase.isascii() or not (8 <= len(phrase) <= 105):
                continue
            low = phrase.lower()
            if low.startswith(bad_prefixes) or "live " in low or contraband_re.search(phrase):
                continue
            out.append({"hs6": hs6, "phrase": phrase})
    if len(out) < 500:
        raise RuntimeError(f"Unexpectedly small HS6 phrase pool ({len(out)}) from {p}")
    return out


# Real ocean liner brand tokens stripped from public IMO vessel names so synthetic
# fictional-carrier B/Ls never print contradicting real-carrier vessel prefixes (`MSC CATERINA`,
# `COSCO DURBAN`, `MAERSK ...`, `CMA CGM ...`, etc. — Pass-4 caught 8.8% leak rate!).
_REAL_LINER_VESSEL_RE = re.compile(
    r"(?:^|\b)(?:"
    r"MSC|MAERSK|CMA\s+CGM|COSCO|HAPAG(?:[\s-]+LLOYD)?|EVER\s+[A-Z]+|EVERGREEN|"
    r"ONE\s+[A-Z]+|OOCL|HMM|YM\s+[A-Z]+|YANG\s+MING|ZIM|WAN\s+HAI|APL|PIL|"
    r"SEALAND|SEA[\s-]+LAND|SITC|RCL|KMTC|ARKAS|TURKON|MEDKON|GRIMALDI|BAHRI|"
    r"MESSINA|NYK|MOL\s+[A-Z]+|K[\s-]+LINE|HAMBURG\s+SUD|TARROS|HYUNDAI|HANJIN|"
    r"CSCL|CSAV|UASC|SAFMARINE|DELMAS|ANL|CNC|GOLD\s+STAR|EMIRATES|ESL\s+[A-Z]+|"
    r"TS\s+[A-Z]+|SM\s+[A-Z]+|SINOKOR|HEUNG[\s-]+A|MATSON|CROWLEY|SWIRE|X[\s-]PRESS"
    r")(?:\b|$)",
    re.IGNORECASE,
)


@functools.lru_cache(maxsize=2)
def load_public_vessel_names(
    path: str | Path = DEFAULT_VESSEL_REGISTRY_PATH,
) -> list[str]:
    """Load clean ASCII public IMO/NOAA cargo vessel names (prefix-free, real-liner-free)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Public vessel registry not found at {p}")
    pref_re = re.compile(r"^(?:M\.?/?V\.?|S\.?/?S\.?|M\.?/?T\.?)\s+", re.IGNORECASE)
    out: list[str] = []
    seen: set[str] = set()
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            raw = str(row.get("name") or "").strip().upper()
            clean = pref_re.sub("", raw).strip()
            if (
                clean
                and clean.isascii()
                and 4 <= len(clean) <= 28
                and re.fullmatch(r"[A-Z0-9][A-Z0-9 .'\-&/]+", clean)
                and not _REAL_LINER_VESSEL_RE.search(clean)
                and clean not in seen
            ):
                seen.add(clean)
                out.append(clean)
    if len(out) < 1000:
        raise RuntimeError(f"Unexpectedly small public vessel pool ({len(out)}) from {p}")
    return out


def _synth_postal(cc: str, rng: random.Random) -> str:
    def d(n: int) -> str:
        return "".join(str(rng.randint(0, 9)) for _ in range(n))

    if cc in ("US", "DE", "FR", "IT", "ES", "EG", "MY", "TH", "SA", "TR", "MX", "ID", "PK", "FI", "MA", "LK", "TW", "JO"):
        return d(5)
    if cc in ("CN", "IN", "SG", "VN", "RO", "CO"):
        return d(6)
    if cc in ("AU", "BE", "ZA", "DK", "NO", "SI", "NZ", "BD", "PH"):
        return d(4)
    if cc in ("SE", "GR"):
        return f"{d(3)} {d(2)}"
    if cc == "PT":
        return f"{d(4)}-{d(3)}"
    if cc == "CL":
        return d(7)
    if cc == "AR":
        return f"C{d(4)}"
    if cc == "IE":
        ch = "ACDEFHKNPRTVWXY"
        return f"{rng.choice(['D', 'T', 'V', 'H'])}{d(2)} {rng.choice(ch)}{d(1)}{rng.choice(ch)}{d(1)}"
    if cc == "NL":
        return f"{d(4)} {rng.choice('ABCDEFGHJKLMNPQRSTVWXYZ')}{rng.choice('ABCDEFGHJKLMNPQRSTVWXYZ')}"
    if cc == "GB":
        return f"{rng.choice(['EC', 'E', 'SW', 'M', 'B', 'L', 'SE'])}{rng.randint(1, 24)} {rng.randint(1, 9)}{rng.choice('ABDEFGHJLNPQRSTUWXYZ')}{rng.choice('ABDEFGHJLNPQRSTUWXYZ')}"
    if cc == "CA":
        ch = "ABCEGHJKLMNPRSTVXY"
        return f"{rng.choice(ch)}{rng.randint(0, 9)}{rng.choice(ch)} {rng.randint(0, 9)}{rng.choice(ch)}{rng.randint(0, 9)}"
    if cc == "BR":
        return f"{d(5)}-{d(3)}"
    if cc == "PL":
        return f"{d(2)}-{d(3)}"
    if cc == "JP":
        return f"{d(3)}-{d(4)}"
    if cc == "KR":
        return d(5)
    if cc in ("AE", "OM", "QA", "KW", "BH"):
        # Calibrate P.O. BOX to Real-Train-600 (~4-6% overall) with authentic spacing variants!
        if rng.random() < 0.20:
            po_lbl = rng.choices(["P.O. BOX", "P.O.BOX", "PO BOX"], weights=[0.45, 0.30, 0.25], k=1)[0]
            return f"{po_lbl} {rng.randint(1000, 98999)}"
        return ""
    if cc == "HK":
        return rng.choice(["KOWLOON", "NEW TERRITORIES", "KWAI CHUNG", "CENTRAL"])
    return d(5)


def synth_phone_number(cc: str, rng: random.Random) -> str:
    """Generate authentic international/local phone numbers calibrated to REAL-749 / Val-60 / Val-Ext-89.

    Distribution:
      - `bare_digits`  (20%): contiguous local/country digits without +, -, (), or spaces (`01223949046`, `048812345`)
      - `plus_sep`     (28%): `+CC AA XXXX XXXX` or `+CC-AA-XXXX-XXXX`
      - `plus_compact` (13%): `+CCAAXXXXXXXX`
      - `zero0`        (15%): `00CC...` with space/dash/compact
      - `local_sep`    ( 8%): `0AA XXXXXXXX` / `0AA-XXXX-XXXX` (no parens)
      - `paren_zero`   (11%): `+CC (0) AA XXXX-XXXX` / `+CC (0AA) XXXXXXX` / `+CC (AA) XXXX XXXX` (matching real 10-13%)
      - `slash_area`   ( 5%): `0AA/XXXXXXX` / `+CC AA/XXXXXXX` (matching real ~5-6% slash area-code phones)
    """
    dial, area_len, local_len = _PHONE_DIAL_BY_CC.get(cc, ("+44", 2, 8))
    dial_digits = dial.lstrip("+")
    area = "".join(str(rng.randint(1, 9) if i == 0 else rng.randint(0, 9)) for i in range(area_len))
    local = "".join(str(rng.randint(2, 9) if i == 0 else rng.randint(0, 9)) for i in range(local_len))
    mid = local_len // 2
    style = rng.choices(
        ["bare_digits", "plus_sep", "plus_compact", "zero0", "local_sep", "paren_zero", "slash_area"],
        weights=[0.20, 0.28, 0.13, 0.15, 0.08, 0.11, 0.05],
        k=1,
    )[0]
    if style == "bare_digits":
        bare_variant = rng.random()
        if bare_variant < 0.55:
            return f"0{area}{local}"
        if bare_variant < 0.80:
            return f"{dial_digits}{area}{local}"
        return f"0{local}" if len(local) >= 7 else f"0{area}{local}"
    if style == "zero0":
        sep = rng.choices([" ", "", "-"], weights=[0.55, 0.35, 0.10], k=1)[0]
        if area:
            return f"00{dial_digits}{sep}{area}{sep}{local}"
        return f"00{dial_digits}{sep}{local}"
    if style == "slash_area":
        if area:
            return rng.choice(
                [
                    f"0{area}/{local}",
                    f"{dial} {area}/{local}",
                    f"0{area}/{local[:mid]}-{local[mid:]}",
                ]
            )
        return f"{dial}/{local}"
    if style == "paren_zero":
        if area:
            pv = rng.random()
            if pv < 0.30:
                return f"{dial} (0) {area} {local[:mid]}-{local[mid:]}"
            if pv < 0.56:
                return f"{dial} (0{area}) {local}"
            if pv < 0.76:
                return f"{dial} ({area}) {local[:mid]} {local[mid:]}"
            if pv < 0.90:
                return f"({dial}-{area}) {local}"
            return f"(00{dial_digits}) 0{area}{local}"
        return f"({dial}) {local[:4]}-{local[4:]}"
    if style == "local_sep":
        if area:
            base_num = rng.choices(
                [
                    f"0{area} {local[:mid]} {local[mid:]}",
                    f"0{area} {local}",
                    f"0{area}-{local}",
                    f"0{area}-{local[:mid]}-{local[mid:]}",
                ],
                weights=[0.42, 0.38, 0.14, 0.06],
                k=1,
            )[0]
        else:
            base_num = f"0{local[:3]} {local[3:]}"
    elif style == "plus_compact":
        base_num = f"{dial}{area}{local}"
    else:
        sep = " " if rng.random() < 0.88 else "-"
        if area:
            if sep == " " and rng.random() < 0.45:
                base_num = f"{dial} {area} {local}"
            else:
                base_num = f"{dial}{sep}{area}{sep}{local[:mid]}{sep}{local[mid:]}"
        else:
            base_num = f"{dial} {local[:4]} {local[4:]}"
    # v33b/v34: ~4.5% realistic phone extension suffixes (`+2034815012EXT:2028`, `04 881 2345 EXT 104`)
    # and ~3.5% shorthand multi-line trailing ranges (`+971 4 2714480/81`) kept verbatim as one string.
    tail_roll = rng.random()
    if tail_roll < 0.045:
        ext_num = rng.randint(101, 4999)
        ext_fmt = rng.choice([f"EXT:{ext_num}", f" EXT:{ext_num}", f" EXT {ext_num}", f" EXT.{ext_num}"])
        return f"{base_num}{ext_fmt}"
    if tail_roll < 0.080 and len(local) >= 6 and int(local[-2:]) <= 95:
        n2 = int(local[-2:]) + 1
        return f"{base_num}/{n2:02d}"
    return base_num


def _synth_phone(cc: str, rng: random.Random) -> str:
    return synth_phone_number(cc, rng)


def sample_open_vocab_company(
    cc: str,
    rng: random.Random,
    *,
    cities_by_cc: Mapping[str, list[str]] | None = None,
    mixed_case_name: bool = False,
    mixed_case_addr: bool = False,
    include_cty_prob: float = 0.78,
    logistics: bool = False,
) -> dict[str, Any]:
    """Construct one reusable company, address, and contact record from public vocabulary."""
    cities = (cities_by_cc or load_geonames_cities())[cc]
    # Weight major commercial cities slightly higher while sampling across the full city list
    if len(cities) > 12 and rng.random() < 0.65:
        city = rng.choice(cities[:12])
    else:
        city = rng.choice(cities)

    region = _COUNTRY_TO_REGION[cc]
    prefixes = _COMPANY_PREFIXES_BY_REGION[region]
    suffix = rng.choice(_LEGAL_SUFFIX_BY_CC[cc])
    pattern = rng.random()
    trade = rng.choice(OFFICE_SERVICES if logistics else _INDUSTRY_CORES)
    if pattern < 0.66:
        brand = rng.choice(prefixes)
        if pattern >= 0.42 and brand != city:
            brand = f"{city} {brand}"
    elif pattern < 0.86:
        word = rng.choice(_STREET_NOUNS)
        partner = rng.choice(
            (
                "GLOBAL", "PRIME", "UNITED", "METRO", "INTER",
                "FIRST", "STAR", "CREST", "LINK", "APEX",
            )
        )
        brand = f"{word}-{partner}" if pattern >= 0.80 else f"{word} {partner}"
    else:
        first = rng.choice(_LAST_NAMES).removeprefix("AL ")
        second = rng.choice(_LAST_NAMES).split()[-1]
        if first.split()[-1] == second:
            brand = f"{first} & SONS"
        else:
            brand = f"{first} {second}" if pattern < 0.95 else f"{first} & {second}"

    style = rng.random()
    raw_name = company_name(
        brand, trade, suffix, city,
        middle_east=region == "ME", logistics=logistics, style=style,
    )
    if style < 0.025:
        raw_name += f' "{rng.choice(_BRAND_STUB_WORDS)}"'

    # Keep the location and country separate from the printable street form.
    st_types = _STREET_TYPES_BY_CC.get(cc, _DEFAULT_STREET_TYPES)
    st_type = rng.choice(st_types)
    st_noun = rng.choice(_STREET_NOUNS)
    st_num = rng.randint(1, 2480)
    # Keep the existing tier probabilities while giving each tier its own
    # range of line openings. A single uniform draw supplies both decisions.
    draw = rng.random()
    if draw < 0.46:
        addr_tier, style = "compact", draw / 0.46
    elif draw < 0.86:
        addr_tier, style = "standard", (draw - 0.46) / 0.40
    else:
        addr_tier, style = "detailed", (draw - 0.86) / 0.14

    unit_bit = ""
    if addr_tier != "compact" or rng.random() < 0.35:
        u_pref = rng.choice(_UNIT_PREFIXES)
        u_val = f"{rng.choice('ABCD')}{rng.randint(1, 45)}" if rng.random() < 0.4 else str(rng.randint(1, 900))
        unit_bit = f"{u_pref} {u_val}"
        if addr_tier == "detailed":
            section = rng.choice([
                f"{rng.randint(2, 18)}/F", f"FLOOR {rng.randint(2, 12)}",
                f"TOWER {rng.choice('ABCD')}{rng.randint(1, 4)}", f"BLOCK {rng.randint(1, 14)}",
            ])
            estate = rng.choice(_STREET_NOUNS)
            building = rng.choice(("PARK", "CENTER", "COMPLEX", "PLAZA", "TOWER"))
            if estate == building:
                building = "CENTER"
            if u_pref in ("FLOOR", "BLOCK"):
                unit_bit = f"UNIT {u_val}"
            unit_bit = f"{unit_bit}, {section}, {estate} {building}"

    # The unnumbered variant is common for a trading estate and uncommon
    # for delivery offices. Postal and country evidence stay independent.
    landmark = not unit_bit and style < (0.14 if logistics else 0.85)
    street = street_line(
        rng, noun=st_noun, kind=st_type, number=st_num, style=style, landmark=landmark,
    )
    district_bit = ""
    if addr_tier == "detailed" or (addr_tier == "standard" and rng.random() < 0.35):
        district_bit = rng.choice(_DISTRICT_SUFFIXES).format(
            sec=rng.randint(1, 24), ph=rng.randint(1, 4), ar=rng.choice(("NORTH", "SOUTH", "EAST", "WEST", "CENTRAL"))
        )

    postal = _synth_postal(cc, rng)
    country_full = TRADING_COUNTRY_NAMES[cc]
    addr_parts = address_start(street, unit_bit, district_bit, style=style, logistics=logistics)
    addr_parts.append(city)
    parenthesize_postal = bool(postal and cc in ("CN", "IN", "EG", "AE", "TR", "IT") and rng.random() < 0.08)
    if postal and (not parenthesize_postal) and rng.random() < 0.72:
        addr_parts.append(postal)

    # Calibrate trailing country to Real-Train-600 (~76% shipper / ~86% consignee); callers omit
    # target.country on non-country-tail addresses so the model grounds country strictly in text!
    include_cty_tail = rng.random() < include_cty_prob
    if include_cty_tail:
        if cc in _COUNTRY_SHORT_TAIL and rng.random() < 0.35:
            cty_tok = rng.choice(_COUNTRY_SHORT_TAIL[cc])
        elif rng.random() < 0.08:
            # Authentic real-B/L trailing ISO-2 suffix (`06012 IT`, `EGYPT (EG)`)
            cty_tok = f"{country_full} ({cc})" if rng.random() < 0.50 else cc
        else:
            cty_tok = country_full
        addr_parts.append(f"{cty_tok} ({postal})" if parenthesize_postal else cty_tok)
    elif parenthesize_postal:
        addr_parts.append(f"({postal})")

    # Vary separators within and between parts, including compact final joins.
    parts_nocomma = [p.replace(", ", " ").replace(",", " ") for p in addr_parts]
    punct_roll = rng.random()
    if punct_roll < 0.24:
        raw_addr = " ".join(parts_nocomma)
    elif punct_roll < 0.31:
        raw_addr = ", ".join(addr_parts[:-1]) + " - " + addr_parts[-1]
    elif punct_roll < 0.56:
        # Exactly 1 comma (e.g. before city/country tail, matching Real-Train-600's 25.3% 1-comma rate!)
        if len(parts_nocomma) >= 2:
            split_i = len(parts_nocomma) - (2 if (len(parts_nocomma) >= 4 and rng.random() < 0.45) else 1)
            raw_addr = " ".join(parts_nocomma[:split_i]) + ", " + " ".join(parts_nocomma[split_i:])
        else:
            raw_addr = " ".join(parts_nocomma)
    elif punct_roll < 0.65:
        dash_sep = rng.choices([" - ", " -", "- ", "-"], weights=[0.62, 0.14, 0.12, 0.12], k=1)[0]
        raw_addr = dash_sep.join(parts_nocomma)
    elif punct_roll < 0.85:
        raw_addr = ", ".join(addr_parts)
    elif punct_roll < 0.91:
        # Tight comma without space on final join(s), e.g., "Toronto,Ontario M6P 3X6"
        if len(addr_parts) >= 3:
            raw_addr = ", ".join(addr_parts[:-2]) + ", " + addr_parts[-2] + "," + addr_parts[-1]
        else:
            raw_addr = ",".join(addr_parts)
    elif punct_roll < 0.96:
        # Dot or hyphen separator on final join, e.g., "SEOUL.KOREA" or "NAGPUR-441122"
        join_c = rng.choice([".", "-"])
        if len(addr_parts) >= 3:
            raw_addr = ", ".join(addr_parts[:-2]) + " " + addr_parts[-2] + join_c + addr_parts[-1]
        else:
            raw_addr = join_c.join(addr_parts)
    else:
        raw_addr = ", ".join(addr_parts) + "."

    # Contact details (realistic title-prefixed, single-name, dual-person, and standard full names!)
    first_n = rng.choice(_FIRST_NAMES)
    last_n = rng.choice(_LAST_NAMES)
    cn_roll = rng.random()
    if cn_roll < 0.24:
        contact_name = f"{rng.choice(('MR.', 'MS.', 'DR.', 'MR'))} {first_n} {last_n}"
    elif cn_roll < 0.31:
        contact_name = first_n
    elif cn_roll < 0.37:
        first_n2 = rng.choice(_FIRST_NAMES)
        last_n2 = rng.choice(_LAST_NAMES)
        contact_name = f"MR. {first_n} {last_n}; MR. {first_n2} {last_n2}"
    else:
        contact_name = f"{first_n} {last_n}"
    phone = synth_phone_number(cc, rng)
    phone2 = synth_phone_number(cc, rng)
    fax = synth_phone_number(cc, rng)
    slug = re.sub(r"[^a-z]", "", brand.lower())[:14]
    tld_pool = _CC_TLDS.get(cc, _BIZ_TLDS)
    biz_dom = f"{slug}.{rng.choice(tld_pool if rng.random() < 0.72 else _BIZ_TLDS)}"
    free_mail = rng.random()
    if free_mail < 0.25:
        dom = rng.choice(_FREEMAIL_DOMAINS)
        mailbox_name = (
            f"{first_n.lower()}.{last_n.split()[-1].lower()}" if free_mail < 0.09 else slug
        )
        mbox = f"{mailbox_name}{rng.randint(10, 999)}"
        lowercase = rng.random() < 0.55
        mbox2 = rng.choice(_MAILBOX_ROLES)
    else:
        dom = biz_dom
        mbox, mbox2, lowercase = email_local_parts(rng, _MAILBOX_ROLES, first_n, last_n)
    email = f"{mbox}@{dom}" if lowercase else f"{mbox}@{dom}".upper()
    email2 = f"{mbox2}@{biz_dom}" if rng.random() < 0.55 else f"{mbox2}@{biz_dom}".upper()
    website = f"www.{biz_dom}"

    name_out = to_realistic_mixed_case(raw_name, mode="title") if mixed_case_name else raw_name
    addr_out = to_realistic_mixed_case(raw_addr, mode="title") if mixed_case_addr else raw_addr
    contact_out = to_realistic_mixed_case(contact_name, mode="title") if mixed_case_name else contact_name

    return {
        "name": name_out,
        "address_line": addr_out,
        "city": city,
        "country": country_full,
        "country_code": cc,
        "country_printed_in_addr": include_cty_tail,
        "contact_name": contact_out,
        "phone": phone,
        "phone2": phone2,
        "fax": fax,
        "email": email,
        "email2": email2,
        "website": website,
    }


def sample_carrier_footer_contact(carrier: Mapping[str, Any], rng: random.Random) -> str:
    """Synthesize a clean Carrier Head-Office / Customer Hotline line for the footer.

    Explicitly anchored as Head Office / Customer Service (NEVER 'Carrier Agency' or
    'Issuing Office', which collides with real destination deliveryAgent blocks!) so the
    extractor learns not to steal carrier hotlines/websites while preserving deliveryAgent recall.
    """
    slug = re.sub(r"[^a-z]", "", str(carrier.get("name") or "carrier").lower().split()[0])[:12] or "carrierline"
    cc_guess = rng.choice(["NL", "DE", "FR", "GB", "SG", "AE", "CN", "JP", "KR", "US", "IT"])
    tel = synth_phone_number(cc_guess, rng)
    dom = f"{slug}{rng.choice(['lines', 'shipping', 'marine', 'cargo'])}.com"
    web = f"www.{dom}"
    style = rng.choices(["web_only", "hotline_web", "hq_tel_web"], weights=[0.40, 0.35, 0.25], k=1)[0]
    if style == "web_only":
        return f"Carrier Terms & Conditions: {web}"
    if style == "hotline_web":
        return f"Global Customer Service Hotline: {tel} | {web}"
    return f"Carrier Head Office Tel: {tel} | Web: {web}"


def sample_carrier_corporate_footer(
    carrier: Mapping[str, Any],
    pol_name: str,
    orig_cc: str,
    rng: random.Random,
) -> list[str]:
    """Synthesize a realistic carrier corporate legal registration or origin-branch signature line.

    Grounded in Real-Train-600's no-deliveryAgent footers (e.g. corporate share capital +
    registered office + R.C.S. / commercial registry, or origin loading-port branch signing
    'As Agent for the Carrier'). Teaches extractors NOT to extract carrier HQ legal lines or
    origin signing branches as `parties.deliveryAgent`!
    """
    c_name = str(carrier.get("name") or "MERIDIAN OCEAN LINES LTD.")
    hq_city = to_realistic_mixed_case(str(carrier.get("hq_city") or "ROTTERDAM"), mode="title")
    hq_cty = to_realistic_mixed_case(str(carrier.get("hq_country") or "NETHERLANDS"), mode="title")
    pol_title = to_realistic_mixed_case(pol_name or "SHANGHAI", mode="title")
    tel = synth_phone_number(orig_cc if orig_cc in _PHONE_DIAL_BY_CC else "NL", rng)
    st_num = rng.randint(4, 240)
    st_nm = to_realistic_mixed_case(rng.choice(("HARBOR", "QUAY", "MARITIME", "OCEAN", "PORT", "TRADE")), mode="title")
    style = rng.choices(["corp_reg", "origin_branch", "carrier_hq_tel"], weights=[0.45, 0.35, 0.20], k=1)[0]
    if style == "corp_reg":
        cap_m = rng.choice([85, 120, 180, 240, 310])
        reg_id = f"{rng.randint(100, 999)} {rng.randint(100, 999)} {rng.randint(100, 999)}"
        return [
            f"CARRIER: {c_name} - Share Capital EUR {cap_m},000,000 | Reg. No. {reg_id} {hq_city}",
            f"Registered Office: {st_num} {st_nm} Quay, {hq_city}, {hq_cty} | Tel: {tel}",
        ]
    if style == "origin_branch":
        return [
            f"{c_name} ({pol_title} Branch) - As Agent for the Carrier",
            f"{pol_title} Maritime Terminal | Origin Desk Tel: {tel}",
        ]
    return [
        f"{c_name} Head Office: {st_num} {st_nm} Plaza, {hq_city}, {hq_cty}",
        f"Commercial Reg. B-{rng.randint(100000, 999999)} | Tel: {tel}",
    ]


def sample_carrier_hq_distractor(carrier: Mapping[str, Any], rng: random.Random) -> str:
    """Synthesize a clean mixed-case carrier head-office masthead/footnote distractor line."""
    hq_city = to_realistic_mixed_case(str(carrier.get("hq_city") or "ROTTERDAM"), mode="title")
    hq_cty_raw = str(carrier.get("hq_country") or "NETHERLANDS").strip().upper()
    hq_cty = to_realistic_mixed_case(hq_cty_raw, mode="title")
    hq_cc = next(
        (cc for cc, nm in TRADING_COUNTRY_NAMES.items() if nm.upper() == hq_cty_raw),
        "NL",
    )
    st_num = rng.randint(10, 480)
    st_nm = to_realistic_mixed_case(rng.choice(("HARBOR", "MARITIME", "QUAY", "PORT", "OCEAN", "TRADE", "COMMERCE")), mode="title")
    st_tp = rng.choice(("Quay", "Tower", "Avenue", "House", "Plaza", "Street"))
    slug = re.sub(r"[^a-z]", "", str(carrier.get("name") or "carrier").lower().split()[0])[:12] or "carrierline"
    tel = synth_phone_number(hq_cc if hq_cc in _PHONE_DIAL_BY_CC else "NL", rng)
    style = rng.choice(["full", "compact", "web"])
    if style == "full":
        return f"Head Office: {st_num} {st_nm} {st_tp}, {hq_city}, {hq_cty} | Tel:{tel} | www.{slug}lines.com"
    if style == "compact":
        return f"Registered Office: {st_num} {st_nm} {st_tp}, {hq_city}, {hq_cty} - Carrier Tariff: www.{slug}shipping.com"
    return f"Carrier Service Center: {hq_city}, {hq_cty} | Customer Care:{tel} | www.{slug}.com"


def sample_carrier_local_office_distractor(
    carrier: Mapping[str, Any],
    pol_name: str,
    orig_cc: str,
    rng: random.Random,
) -> tuple[str, list[str]]:
    """Synthesize a multi-line non-target Carrier HQ / Origin Branch / Booking Office block.

    Explicitly captioned as CARRIER HEADQUARTERS / ORIGIN BOOKING OFFICE / ISSUING BRANCH /
    CARRIER LOCAL OFFICE / REGISTERED OFFICE (NEVER 'For Delivery of Goods Apply To' or
    'Discharge Port Agent'!), giving negative (`deliveryAgent=None`) B/Ls realistic multi-line
    office + address + phone + email distractors so extractors learn the exact semantic boundary
    between carrier corporate/origin offices and destination delivery agents.
    """
    c_name = str(carrier.get("name") or "NORDIC LINE SHIPPING LTD.").strip()
    hq_city = to_realistic_mixed_case(str(carrier.get("hq_city") or "ROTTERDAM"), mode="title")
    hq_cty = to_realistic_mixed_case(str(carrier.get("hq_country") or "NETHERLANDS"), mode="title")
    pol_title = to_realistic_mixed_case(pol_name or "SHANGHAI", mode="title")
    orig_cty_title = to_realistic_mixed_case(
        str(TRADING_COUNTRY_NAMES.get(orig_cc.upper(), "CHINA")), mode="title"
    )
    dial_cc = orig_cc.upper() if orig_cc.upper() in _PHONE_DIAL_BY_CC else "NL"
    tel = synth_phone_number(dial_cc, rng)
    slug = re.sub(r"[^a-z]", "", c_name.lower().split()[0])[:12] or "carrierline"
    st_num = rng.randint(5, 420)
    st_nm = to_realistic_mixed_case(
        rng.choice(("HARBOR", "QUAY", "MARITIME", "PORT", "COMMERCE", "TRADE", "TERMINAL", "CUSTOMS")),
        mode="title",
    )
    st_tp = rng.choice(("Quay", "Boulevard", "Road", "Avenue", "Street", "Plaza"))
    style = rng.choices(
        ("origin_branch", "booking_office", "carrier_hq", "issuing_office"),
        weights=(0.32, 0.24, 0.24, 0.20),
        k=1,
    )[0]
    if style == "origin_branch":
        cap = rng.choice(["ORIGIN ISSUING BRANCH", "CARRIER ORIGIN OFFICE", "LOADING PORT BRANCH"])
        lines = [
            f"{c_name} ({pol_title} Branch)",
            f"{st_num} {st_nm} {st_tp}, {pol_title}, {orig_cty_title}",
            f"Tel: {tel} | Email: ops.{pol_title.lower().split()[0][:10]}@{slug}line.com",
        ]
        return cap, lines
    if style == "booking_office":
        cap = rng.choice(["BOOKING OFFICE", "CARRIER BOOKING DESK", "EXPORT DOCUMENTATION OFFICE"])
        lines = [
            f"{c_name} - Export Booking Desk",
            f"Suite {rng.randint(200, 1800)}, {st_num} {st_nm} {st_tp}, {pol_title}",
            f"Customer Service Tel: {tel} | www.{slug}line.com",
        ]
        return cap, lines
    if style == "carrier_hq":
        cap = rng.choice(["CARRIER HEADQUARTERS", "CARRIER REGISTERED OFFICE", "HEAD OFFICE & REGISTRY"])
        reg_id = f"{rng.randint(100, 999)} {rng.randint(100, 999)} {rng.randint(100, 999)}"
        lines = [
            c_name,
            f"{st_num} {st_nm} {st_tp}, {hq_city}, {hq_cty}",
            f"Reg. No. {reg_id} | Tel: {tel}",
        ]
        return cap, lines
    cap = rng.choice(["ISSUING OFFICE", "CARRIER LOCAL OFFICE (ORIGIN)", "B/L ISSUING BRANCH"])
    lines = [
        f"{c_name} - {pol_title} Issuing Office",
        f"{st_num} {st_nm} {st_tp}, {pol_title}, {orig_cty_title}",
        f"Docs Tel: {tel} | docs@{slug}shipping.com",
    ]
    return cap, lines


def sample_open_vocab_commodity(
    *,
    is_reefer: bool,
    is_breakbulk: bool,
    rng: random.Random,
    phrase_bank_commodities: list[dict[str, Any]] | None = None,
    is_dg: bool = False,
) -> dict[str, Any]:
    """Sample a highly diverse R35 commodity covering ALL 44 package families, 12 materials,
    12 qualifiers, and all 3 locked physical handling categories with Real-600 head calibration.
    """
    all_hs = load_hs6_commercial_phrases()
    hs_by_ch2: dict[str, list[dict[str, str]]] = {}
    for rec_h in all_hs:
        hs_by_ch2.setdefault(rec_h["hs6"][:2], []).append(rec_h)

    # Filter the 44-family maritime catalog by physical compatibility (reefer / breakbulk)
    if is_reefer:
        elig_specs = [s for s in _R35_ALL_FAMILY_CATALOG if s[6]]
    elif is_breakbulk:
        elig_specs = [s for s in _R35_ALL_FAMILY_CATALOG if s[7]]
    else:
        elig_specs = list(_R35_ALL_FAMILY_CATALOG)

    # On 8% of docs pull curated phrase_bank commodity while strictly obeying §17.1 exclusivity!
    if phrase_bank_commodities and rng.random() < 0.08:
        if is_breakbulk:
            cands = [c for c in phrase_bank_commodities if c.get("is_breakbulk")] or phrase_bank_commodities
        elif is_reefer:
            cands = [c for c in phrase_bank_commodities if c.get("is_reefer")] or phrase_bank_commodities
        else:
            cands = [c for c in phrase_bank_commodities if not c.get("is_reefer") and not c.get("is_breakbulk")] or phrase_bank_commodities
        base = dict(rng.choice(cands))
        # Direct callers can bypass the file loader. Never repair a missing
        # noun at draw time or erase conflicting source evidence.
        validate_commodity_package(base)
        base["declared_package"] = package_declaration(base)
        # Sample optional detail separately. The source axes stay intact because
        # the supplied wording can already declare a modifier or a second level.
        base["sample_optional_modifiers"] = (
            base["package_family"] == "OTHER_PACKAGE_TYPE" or rng.random() >= 0.78
        )
        base["package_qualifiers"] = sorted(set(base.get("package_qualifiers") or []))
        desc_s = str(base["description"]).upper()
        if rng.random() < 0.09:
            desc_s = to_realistic_mixed_case(desc_s, mode="sentence")
        base["description"] = desc_s
        if is_reefer:
            base["handling_options"] = [
                "VENTILATION: 20 CBM/HR",
                "VENTILATION: 15% OPEN",
                "VENT 15",
                "VENTILATION CLOSED",
                "WITH DESIGNATED VENTILATION CLOSED",
                "HUMIDITY 85%",
                "HUMIDITY: 85% MAX",
                "DEHUMIDIFICATION: 65% RH",
                "COLD TREATMENT PROTOCOL APPLIED",
                "SHOULD BE STORED IN A COLD & CLEAN PLACE",
            ]
        return base

    if is_breakbulk:
        # Authentic Ro-Ro / breakbulk / heavy-machinery mix (~40% VEHICLE + UNPACKAGED + UNIT on c=0 docs!)
        _bb_boost = {
            "VEHICLE": 16.0,
            "UNPACKAGED": 16.0,
            "UNIT": 9.5,
            "CRATE": 5.5,
            "BUNDLE": 5.0,
            "COIL": 3.0,
            "BULK": 4.5,
            "PIECE": 4.5,
        }
        elig_weights = [_bb_boost.get(s[0], s[1] * 0.55) for s in elig_specs]
    else:
        elig_weights = [s[1] for s in elig_specs]
    chosen_spec = rng.choices(elig_specs, weights=elig_weights, k=1)[0]
    fam, _w, ch2_pool, q_rng, kg_rng, cbm_rng, _ok_r, _ok_bb = chosen_spec

    # Draw a matching UKGT HS6 phrase for that package family's commodity chapters
    # - For dangerous goods: restrict to industrial chemical/battery/fuel HS chapters.
    # - For reefers: restrict to physically temperature-controlled food/pharma/chemical chapters!
    dg_ch2 = ("28", "29", "32", "33", "34", "36", "38", "39", "85")
    reefer_ch2 = ("02", "03", "04", "07", "08", "16", "20", "21", "29", "30")
    if is_dg:
        eff_ch2_pool: tuple[str, ...] = dg_ch2
    elif is_reefer:
        overlap_r = tuple(c for c in ch2_pool if c in reefer_ch2)
        eff_ch2_pool = overlap_r or reefer_ch2
    else:
        eff_ch2_pool = ch2_pool
    hs_cands: list[dict[str, str]] = []
    for c2 in eff_ch2_pool:
        hs_cands.extend(hs_by_ch2.get(c2) or [])
    if not is_reefer:
        dry_cands = [
            h for h in hs_cands
            if not re.search(r"\b(?:FROZEN|CHILLED|REFRIGERATED|DEEP[- ]?FROZEN)\b", str(h.get("phrase") or ""), re.I)
        ]
        if dry_cands:
            hs_cands = dry_cands
    rec = rng.choice(hs_cands or all_hs)
    hs6 = rec["hs6"]
    ch2 = hs6[:2]

    # Calibrated 3-axis package material (~11-12% overall, covering ALL 12 materials incl. GLASS!)
    mat: str | None = None
    if fam in _MATERIAL_COMPATIBLE_FAMILIES:
        mat_prob = (
            0.65
            if fam in ("BOTTLE", "OTHER_PACKAGE_TYPE")
            else (0.45 if fam in ("CASK", "CAN", "JERRICAN", "CYLINDER", "TUBE") else 0.15)
        )
        if rng.random() < mat_prob:
            mat = rng.choice(_MATERIAL_COMPATIBLE_FAMILIES[fam])

    # Calibrated 3-axis package qualifiers (~8% overall, covering ALL 12 qualifiers, ALWAYS sorted unique!)
    quals: list[str] = []
    if fam in _QUALIFIER_COMPATIBLE_FAMILIES:
        q_prob = 0.55 if fam == "BULK" else (
            0.40 if fam in ("UNPACKAGED", "BALE", "INTERMEDIATE_BULK_CONTAINER", "OCTABIN", "SACK", "FLEXIBAG", "FLEXITANK") else 0.14
        )
        if rng.random() < q_prob:
            q_choices = _QUALIFIER_COMPATIBLE_FAMILIES[fam]
            quals = sorted({rng.choice(q_choices)})

    # Strict §17.1 mutual exclusivity: type_of_packages ONLY for OTHER_PACKAGE_TYPE!
    type_of_packages: str | None = rng.choice(_OTHER_PACKAGE_NOUNS) if fam == "OTHER_PACKAGE_TYPE" else None

    # Realistic description length & style variety calibrated to Real-Train-600 (p25=17, p50=30, p90=97)!
    base_phrase = rec["phrase"].strip().rstrip(".")
    style_roll = rng.random()
    if style_roll < 0.48:
        short_p = re.split(r"[,;]", base_phrase)[0].strip()
        if len(short_p) > 36:
            trimmed = re.split(r"\s+(?:of|with|without|for|in|exceeding|whether)\s+", short_p, maxsplit=1, flags=re.I)[0].strip()
            if len(trimmed) >= 12:
                short_p = trimmed
        desc_raw = short_p if len(short_p) >= 10 else base_phrase
    elif style_roll < 0.80:
        desc_raw = base_phrase
        if len(desc_raw) < 55 and rng.random() < 0.45:
            tail = rng.choice(_COMMERCIAL_SPEC_TAILS).format(
                code=f"{rng.choice('ABCDEFGH')}{rng.randint(100, 990)}",
                brand=rng.choice(_BRAND_STUB_WORDS),
                po=rng.randint(10000, 99999),
                pct=rng.randint(2, 9),
                ser=f"{rng.choice('ABCDEFGH')}{rng.choice('JKLMNPQRST')}{rng.randint(100000, 999999)}",
                din=rng.choice([912, 931, 933, 934, 125, 127]),
            )
            desc_raw = f"{desc_raw}, {tail}"
    else:
        same_ch = [r for r in (hs_by_ch2.get(ch2) or all_hs) if r["hs6"] != hs6]
        rec2 = rng.choice(same_ch or all_hs)
        p1 = re.split(r"[,;]", base_phrase)[0].strip()
        p2 = re.split(r"[,;]", rec2["phrase"])[0].strip()
        desc_raw = f"{p1}; {p2}"

    # Authentic inch/dimension & quoted-brand spec tails (~9% of descriptions) for JSON `\"` AND `'` handling
    # (including single-quoted brand tokens `'AL HAMD 'BRAND'` / `'KRONOS' BRAND` that broke doc_684f442c38!)
    if rng.random() < 0.09:
        q_brand = rng.choice(_BRAND_STUB_WORDS)
        q_style = rng.choices(
            ["inch_dim", "quoted_brand", "single_quoted_brand", "inch_and_brand"],
            weights=[0.35, 0.28, 0.25, 0.12],
            k=1,
        )[0]
        if q_style == "inch_dim":
            sz_in = rng.choice([6, 8, 12, 16, 20, 24, 36, 48, 56])
            wt_in = rng.choice(["0.500", "0.750", "1.000", "1.250"])
            q_tail = rng.choice([f'SIZE {sz_in}"', f'{sz_in}" OD X {wt_in}" W.T.', f'WIDTH {sz_in}"'])
        elif q_style == "quoted_brand":
            q_tail = rng.choice([f'BRAND "{q_brand}"', f'SERIES "{q_brand}"', f'"{q_brand}" GRADE'])
        elif q_style == "single_quoted_brand":
            q_tail = rng.choice(
                [
                    f"'{q_brand}' BRAND",
                    f"'{q_brand} 'BRAND'",
                    f"BRAND '{q_brand}'",
                    f"'{q_brand}' GRADE",
                ]
            )
        else:
            sz_in = rng.choice([12, 16, 20, 24])
            q_tail = f'SIZE {sz_in}" BRAND "{q_brand}"'
        desc_raw = f"{desc_raw}, {q_tail}"

    if rng.random() < 0.09:
        desc_final = to_realistic_mixed_case(desc_raw, mode=rng.choice(["sentence", "title"]))
    else:
        desc_final = desc_raw.upper()

    hs_codes = [hs6]
    same_ch_hs = [r["hs6"] for r in (hs_by_ch2.get(ch2) or all_hs) if r["hs6"] != hs6]
    if same_ch_hs:
        hs_multi_roll = rng.random()
        if hs_multi_roll < 0.085:
            # Authentic multi-HS manifests (3-7 distinct same-chapter HS codes -> ~5.1% overall, matching Real 3.7-6.7%!)
            k_extra = rng.choices([2, 3, 4, 5, 6], weights=[0.40, 0.28, 0.16, 0.10, 0.06], k=1)[0]
            hs_codes.extend(rng.sample(same_ch_hs, k=min(k_extra, len(same_ch_hs))))
        elif hs_multi_roll < (0.35 if ";" in desc_final else 0.175):
            hs_codes.append(rng.choice(same_ch_hs))
    hs_codes = list(dict.fromkeys(hs_codes))

    # All 3 locked Section 17.5 physical UN/EDIFACT SG14 HAN handling instruction categories!
    # Cat 1: Care/Stackability/Storage | Cat 2: Vessel Stowage/Deck/Hold/IMDG-EmS | Cat 3: Reefer Vent/Humidity
    if is_reefer:
        handling_opts = [
            "VENT.: 20 CBM/H",
            "VENTILATION: 20 CBM/HR",
            "VENTILATION: 15% OPEN",
            "VENT 15",
            "VENTILATION CLOSED",
            "WITH DESIGNATED VENTILATION CLOSED",
            "HUMIDITY 85%",
            "HUMIDITY: 85% MAX",
            "DEHUMIDIFICATION: 65% RH",
            "COLD TREATMENT PROTOCOL APPLIED",
            "SHOULD BE STORED IN A COLD & CLEAN PLACE",
        ]
    elif is_dg:
        handling_opts = [
            "STOWAGE:A",
            "STOWAGE CATEGORY A",
            "STOWAGE CATEGORY B - CLEAR OF LIVING QUARTERS",
            "CARGO LOADED ON DECK",
            "SHIPPED ON DECK AT SHIPPER'S SOLE RISK",
            "IMDG SEGREGATION GROUP - ALKALIS",
            "EmS F-A, S-B",
            "EmS F-E, S-E",
            "STOW AWAY FROM HEAT SOURCES",
        ]
    elif ch2 in ("69", "70", "85", "90"):
        handling_opts = [
            "FRAGILE - HANDLE WITH CARE",
            "KEEP DRY",
            "UNSTACKABLE",
            "NONSTACKABLE",
            "NON STACKABLE",
            "DO NOT STACK",
            "THIS SIDE UP",
        ]
    elif ch2 in ("44", "68", "72", "73", "84", "87"):
        handling_opts = [
            "CARGO LOADED ON DECK",
            "Shipped on deck at shipper's sole risk",
            "STOWED INTO HOLDS NUMBER 1 AND 2",
            "UNSTACKABLE",
            "NONSTACKABLE",
            "HANDLE WITH CARE",
            "NO HOOKS",
            "NO SEGREGATION AS TO PARCELS",
        ]
    elif ch2 in ("48", "52", "54", "61", "62"):
        handling_opts = [
            "KEEP DRY",
            "STORE IN DRY PLACE",
            "PROTECT FROM MOISTURE",
            "UNSTACKABLE",
            "NO HOOKS",
        ]
    else:
        handling_opts = [
            "KEEP DRY",
            "HANDLE WITH CARE",
            "STORE IN COOL AND DRY PLACE",
            "SHOULD BE STORED IN A COLD & CLEAN PLACE",
            "UNSTACKABLE",
            "STOW UNDER DECK",
            "THIS SIDE UP",
        ]

    temp_c: float | None = None
    if is_reefer:
        # Match setpoint sign strictly to commodity physics (frozen meat/fish/prepared vs chilled produce/pharma/chem)
        if ch2 in ("02", "03", "16"):
            temp_c = rng.choice([-20.0, -18.0, -15.0])
        elif ch2 in ("04", "21"):
            temp_c = rng.choice([-18.0, 2.0, 4.0])
        else:
            temp_c = rng.choice([2.0, 4.0, 6.0, 12.0])

    sample_marks = [
        f"PO {rng.randint(10000, 99999)}",
        f"LOT {rng.choice('ABCDEFGH')}{rng.randint(100, 999)}/{rng.randint(25, 26)}",
    ]

    return {
        "description": desc_final,
        "hs_codes": hs_codes,
        "package_family": fam,
        "package_material": mat,
        "package_qualifiers": quals,
        "type_of_packages": type_of_packages,
        "typical_qty_range": list(q_rng),
        "unit_gross_kg_range": list(kg_rng),
        "unit_cbm_range": list(cbm_rng),
        "is_reefer": is_reefer,
        "is_breakbulk": is_breakbulk,
        "temp_celsius": temp_c,
        "sample_marks": sample_marks,
        "handling_options": handling_opts,
    }
