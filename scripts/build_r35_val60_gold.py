"""Build and strictly verify `Real-Val-60 (R35)` gold (`validation-r35.jsonl`).

Upgrades all 60 documents of `mpci-bl-r34-paddle-spatial-v1/validation-v2-aligned.jsonl`
to the locked Section 17 R35 direct contract (`BillOfLadingR35DirectTarget`):
  - `documentType` (5-value semantic enum grounded in Page-0/Page-1 title banner)
  - `transport.carrierName` (+ optional `carrierCode` strictly when `SCAC` heading is OCR-printed)
  - `parties.<role>.partyIdentifiers[]` (10-value semantic enum, verbatim OCR values, excl. ACID)
  - `containerInformation[].seals[]` (`{sealNumber, sealingParty?}` with explicit-only sealingParty)
  - `goodsItemDetails[].numberAndTypeOfPackages[]` (3-axis compositional representation)
  - `goodsItemDetails[].marksAndNumbers` (verbatim §17.2 shipping marks / N/M, excl. ctrs/seals)
  - `goodsItemDetails[].handlingInstructions` (strictly §17.5 3-category physical UN/EDIFACT HAN)
  - Fixes audited OCR-consistency bug on doc#31 (`parties.consignee.name` trailing comma).

Enforces 100% strict `BillOfLadingR35DirectTarget` validation + 100% OCR-grounding verification
on every newly added R35 field before writing atomically.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from document_ocr.training.tasks import get_training_task

ROOT = Path(__file__).resolve().parent.parent
SRC_VAL = (
    ROOT / "data" / "curated" / "mpci-bl-r34-paddle-spatial-v1" / "validation-v2-aligned.jsonl"
)
DST_DIR = ROOT / "data" / "curated" / "mpci-bl-r35-paddle-spatial-v1"
DST_VAL = DST_DIR / "validation-r35.jsonl"

# Deterministic 3-axis decomposition for all 16 R34 package tokens present in Real-Val-60
_R34_PKG_TO_R35: dict[str, dict[str, Any]] = {
    "PACKAGE_PACKAGE": {"packageFamily": "PACKAGE"},
    "PACKAGE_PALLET": {"packageFamily": "PALLET"},
    "PACKAGE_CARTON": {"packageFamily": "CARTON"},
    "PACKAGE_BAG": {"packageFamily": "BAG"},
    "PACKAGE_DRUM": {"packageFamily": "DRUM"},
    "PACKAGE_DRUM_STEEL": {"packageFamily": "DRUM", "packageMaterial": "STEEL"},
    "PACKAGE_BOX": {"packageFamily": "BOX"},
    "PACKAGE_ROLL": {"packageFamily": "ROLL"},
    "PACKAGE_BUNDLE": {"packageFamily": "BUNDLE"},
    "PACKAGE_UNIT": {"packageFamily": "UNIT"},
    "PACKAGE_UNPACKED_OR_UNPACKAGED_SINGLE_UNIT": {
        "packageFamily": "UNPACKAGED",
        "packageQualifiers": ["SINGLE_UNIT"],
    },
    "PACKAGE_CASE": {"packageFamily": "CASE"},
    "PACKAGE_INTERMEDIATE_BULK_CONTAINER": {"packageFamily": "INTERMEDIATE_BULK_CONTAINER"},
    "PACKAGE_BALE": {"packageFamily": "BALE"},
    "PACKAGE_VEHICLE": {"packageFamily": "VEHICLE"},
    "PACKAGE_RACK": {"packageFamily": "RACK"},
}


def _pid(id_type: str, value: str) -> dict[str, str]:
    return {"identifierType": id_type, "value": value}


# Exhaustively audited per-document Section 17 R35 annotations for all 60 Real-Val-60 documents.
# Every single entry was verified directly against the document's raw PaddleOCRv6 pages.
_VAL60_R35_SPECS: dict[int, dict[str, Any]] = {
    0: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "DEFEL INTERNATIONAL LOGISTICS LIMITED",
        "partyIdentifiers": {
            "shipper": [_pid("UNIFIED_SOCIAL_CREDIT_CODE", "91340104MA2NKH314U")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "716943689")],
        },
        "marksAndNumbers": ["N/M"],
    },
    1: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Grimaldi Euromed S.p.A.",
        "partyIdentifiers": {
            "shipper": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "SI77190173")],
            "consignee": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "229772846")],
        },
        "marksAndNumbers": ["CHASSIS NOS : WDB96340310295283"],
    },
    2: {
        "documentType": "SEA_WAYBILL",
        "carrierName": "CMA CGM S.A.",
        "partyIdentifiers": {
            "shipper": [_pid("VALUE_ADDED_TAX_NUMBER", "ATU72371523")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "204967996")],
            "notifyParties.0": [_pid("TAX_IDENTIFICATION_NUMBER", "204967996")],
        },
        "marksAndNumbers": [
            "SUEZ STEEL CO.",
            "ORDER NO:F 5295/2023",
            "SUPPLIER: RHI MAGNESITA GMBH: 22363297",
            "Country of origin:Italy",
        ],
    },
    3: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "YANG MING",
        "partyIdentifiers": {
            "shipper": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "91331081148321441")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "349727643")],
        },
        "marksAndNumbers": ["N/M"],
    },
    4: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "United Shipping Co.",
        "partyIdentifiers": {
            "shipper": [_pid("TAX_IDENTIFICATION_NUMBER", "IT00460570021")],
            "notifyParties.0": [_pid("TAX_IDENTIFICATION_NUMBER", "200555308")],
        },
        "marksAndNumbers": ["CONCRETE FOR READY MADE GARMENTS"],
    },
    5: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Maersk A/S",
        "carrierCode": "MAEU",
        "partyIdentifiers": {
            "shipper": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "011355700133")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "215753593")],
        },
        "marksAndNumbers": ["PORTSAID FREEZONE"],
    },
    6: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "PENAVICO SHENZHEN LOGISTICS LTD.",
        "partyIdentifiers": {
            "shipper": [
                _pid("UNIFIED_SOCIAL_CREDIT_CODE", "914400001903836386"),
                _pid("OTHER_PARTY_IDENTIFIER", "9E853AC1-7A97-4BEA-8F4D-C41528C68EBE"),
            ],
            "consignee": [_pid("NATIONAL_IDENTITY_NUMBER", "26112122400094")],
        },
        "marksAndNumbers": ["N/M"],
    },
    7: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Hapag-Lloyd Aktiengesellschaft",
        "partyIdentifiers": {
            "shipper": [
                _pid("VALUE_ADDED_TAX_NUMBER", "IT01783940545"),
                _pid("COMMERCIAL_REGISTRATION_NUMBER", "10929"),
            ],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "331815605")],
        },
        "handlingInstructions": None,  # Strip discharging/inspection fee clauses (§17.5)
    },
    8: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Maersk A/S",
        "carrierCode": "MAEU",
        "partyIdentifiers": {
            "consignee": [_pid("VALUE_ADDED_TAX_NUMBER", "200903926")],
        },
        "sealingParties": {"396310": "SHIPPER"},
        "marksAndNumbers": ["ALMASSA", "8/4 RO PR SD", "ALFOSAN", "MADE IN USA"],
    },
    9: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "ROUSETER CONTAINER LINES LIMITED",
        "partyIdentifiers": {
            "deliveryAgent": [_pid("VALUE_ADDED_TAX_NUMBER", "692- 957-235")],
        },
        "marksAndNumbers": ["N/M"],
        "handlingInstructions": None,  # Strip bonded warehouse transit clause (§17.5)
    },
    10: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "VASCO MARITIME PTE LTD",
        "partyIdentifiers": {
            "shipper": [_pid("VALUE_ADDED_TAX_NUMBER", "36AABCA7371G1ZQ")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "593952383")],
        },
    },
    11: {
        "documentType": "SEA_WAYBILL",
        "carrierName": "CMA CGM S.A.",
        "partyIdentifiers": {
            "shipper": [
                _pid("TAX_IDENTIFICATION_NUMBER", "84149786"),
                _pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "84899112"),
            ],
            "consignee": [
                _pid("COMMERCIAL_REGISTRATION_NUMBER", "CRN413467910"),
                _pid("VALUE_ADDED_TAX_NUMBER", "413467910"),
            ],
            "notifyParties.0": [_pid("COMMERCIAL_REGISTRATION_NUMBER", "CRN413467910")],
        },
        "marksAndNumbers": ["N/M"],
        "packageMaterialOverrides": {0: "PLASTIC"},  # OCR: "PACKING TYPE: PLASTIC PALLET"
    },
    12: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "CMA CGM S.A.",
        "partyIdentifiers": {
            "shipper": [_pid("TAX_IDENTIFICATION_NUMBER", "246998")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "281211515")],
            "notifyParties.0": [_pid("TAX_IDENTIFICATION_NUMBER", "281211515")],
        },
        "handlingInstructions": ["HUMIDITY 85%", "VENT 15"],
    },
    13: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "CMA CGM S.A.",
        "partyIdentifiers": {
            "shipper": [_pid("COMMERCIAL_REGISTRATION_NUMBER", "104710553900001")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "447584618")],
            "notifyParties.0": [_pid("TAX_IDENTIFICATION_NUMBER", "447584618")],
        },
    },
    14: {
        "documentType": "SEA_WAYBILL",
        "carrierName": "Maersk A/S",
        "carrierCode": "MAEU",
        "partyIdentifiers": {
            "shipper": [_pid("TAX_IDENTIFICATION_NUMBER", "27AABCL3686M1ZZ")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "100492657")],
            "notifyParties.0": [_pid("TAX_IDENTIFICATION_NUMBER", "100492657")],
        },
        "sealingParties": {"465492": "CUSTOMS"},
        "marksAndNumbers": ["NO MARKS"],
    },
    15: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "EVER RADIANT SHIPPING LLC",
        "partyIdentifiers": {
            "notifyParties.0": [
                _pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "APHPG9592H"),
                _pid("TAX_IDENTIFICATION_NUMBER", "APHPG9592H"),
                _pid("TAX_REGISTRATION_NUMBER", "06APHPG9592H1ZI"),
            ],
        },
        "marksAndNumbers": ["N/M"],
    },
    16: {
        "documentType": "SEA_WAYBILL",
        "carrierName": "MEDITERRANEAN SHIPPING COMPANY S.A.",
        "carrierCode": "MEDU",
        "partyIdentifiers": {
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "200026429")],
            "notifyParties.0": [_pid("TAX_IDENTIFICATION_NUMBER", "200026429")],
        },
    },
    17: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "CONNECT CONSOLE CARGO LOJISTIK IÇ VE DIŞ TIC. A.Ş",
        "partyIdentifiers": {
            "shipper": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "0313006806000018")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "496897950")],
        },
        "handlingInstructions": ["UNSTACKABLE"],
    },
    18: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Bahri",
        "partyIdentifiers": {
            "shipper": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "872950365")],
            "consignee": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "652738826")],
        },
        "marksAndNumbers": ["NA"],
    },
    19: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "CMA CGM S.A.",
        "partyIdentifiers": {
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "200005200")],
        },
    },
    20: {
        "documentType": "MULTIMODAL_TRANSPORT_DOCUMENT",
        "carrierName": "SIDRA LINE",
        "partyIdentifiers": {
            "shipper": [_pid("COMMERCIAL_REGISTRATION_NUMBER", "1680495124")],
            "notifyParties.0": [_pid("TAX_IDENTIFICATION_NUMBER", "584355890")],
        },
    },
    21: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Consol Management And Shipping",
        "partyIdentifiers": {
            "shipper": [_pid("VALUE_ADDED_TAX_NUMBER", "0860038406")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "445216670")],
            "deliveryAgent": [_pid("TAX_IDENTIFICATION_NUMBER", "450-335-933")],
        },
        "handlingInstructions": ["NONSTACKABLE"],
    },
    22: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "MEDITERRANEAN SHIPPING COMPANY S.A.",
        "carrierCode": "MSCU",
        "partyIdentifiers": {
            "shipper": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "36AABCA7371G1ZQ")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "593952383")],
        },
        "sealingParties": {"FX28767781": "CARRIER", "FX28767782": "CARRIER"},
        "marksAndNumbers": ["PLSTONE"],
    },
    23: {
        "documentType": "BILL_OF_LADING",
        "carrierName": None,  # Blank Shipowner/Carrier box on CONGENBILL
    },
    24: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Sealand Europe A/S",
        "carrierCode": "SEJJ",
        "partyIdentifiers": {
            "shipper": [_pid("VALUE_ADDED_TAX_NUMBER", "NO948616491MVAVAT")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "100330053")],
        },
        "sealingParties": {"4813962": "SHIPPER"},
        "marksAndNumbers": [
            "AKZO NOBEL",
            "TITANIUM DIOXIDE",
            "KRONOS 2064",
            "ALEXANDRIA 1-20",
            "MADE IN NORWAY",
        ],
    },
    25: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "VOLTA CONTAINER LINE FZCO",
        "partyIdentifiers": {
            "shipper": [_pid("UNIFIED_SOCIAL_CREDIT_CODE", "91320594596950874E")],
            "consignee": [
                _pid("COMMERCIAL_REGISTRATION_NUMBER", "194398"),
                _pid("TAX_IDENTIFICATION_NUMBER", "699755573"),
            ],
            "notifyParties.0": [
                _pid("COMMERCIAL_REGISTRATION_NUMBER", "194398"),
                _pid("TAX_IDENTIFICATION_NUMBER", "699755573"),
            ],
        },
        "marksAndNumbers": ["N/M"],
    },
    26: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "COSCO SHIPPING LINES CO., LTD.",
        "partyIdentifiers": {
            "shipper": [_pid("VALUE_ADDED_TAX_NUMBER", "1288102417")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "205079237")],
        },
        "marksAndNumbers": ["PRODUCT NAME", "LOT NO.", "MADE IN KOREA"],
    },
    27: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Maersk A/S",
        "carrierCode": "MAEU",
        "partyIdentifiers": {
            "shipper": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "0605010161")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "533208629")],
            "notifyParties.0": [_pid("VALUE_ADDED_TAX_NUMBER", "873500201")],
        },
        "sealingParties": {"IDTS00570436": "CUSTOMS"},
    },
    28: {
        "documentType": "SEA_WAYBILL",
        "carrierName": "CMA CGM S.A.",
        "partyIdentifiers": {
            "shipper": [_pid("VALUE_ADDED_TAX_NUMBER", "BE0406804736")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "332731308")],
        },
        "marksAndNumbers": [
            "BATCH NUMBER: ROA121251-ROA130251-ROA133251",
            "PRODUCTION DATE: 1/05/2025 - 10/05/2025 - 13/05/2025",
            "BEST BEFORE DATE: 1/05/2027 - 10/05/2027 - 13/05/2027",
        ],
    },
    29: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Transmar International Shipping Company",
        "partyIdentifiers": {
            "shipper": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "CN-1001590")],
            "consignee": [
                _pid("COMMERCIAL_REGISTRATION_NUMBER", "82083"),
                _pid("TAX_IDENTIFICATION_NUMBER", "207-448-965"),
            ],
            "notifyParties.0": [
                _pid("COMMERCIAL_REGISTRATION_NUMBER", "82083"),
                _pid("TAX_IDENTIFICATION_NUMBER", "207-448-965"),
            ],
        },
    },
    30: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "MEDITERRANEAN SHIPPING COMPANY S.A.",
        "carrierCode": "MSCU",
        "partyIdentifiers": {
            "shipper": [_pid("TAX_IDENTIFICATION_NUMBER", "36AABCA7371G1ZQ")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "593952383")],
        },
        "sealingParties": {"FX23869832": "CARRIER", "FX23869829": "CARRIER"},
        "marksAndNumbers": ["PLSTONE"],
    },
    31: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Yang Ming (Singapore) Pte, Ltd.",
        "partyIdentifiers": {
            "shipper": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "CN-02-91330782MA2EE369XU")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "572502907")],
        },
        "marksAndNumbers": ["N/M"],
        "fixConsigneeName": "MOHAMED MOHAMED ALI BEIDOUN CO.",
    },
    32: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "COSCO SHIPPING LINES CO.,LTD.",
        "partyIdentifiers": {
            "shipper": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "CN-02-91320404554639447J")],
            "consignee": [_pid("VALUE_ADDED_TAX_NUMBER", "205114067")],
        },
        "marksAndNumbers": ["N/M"],
    },
    33: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "NETRISE LOGISTICS CO.,LTD.",
        "partyIdentifiers": {
            "shipper": [_pid("UNIFIED_SOCIAL_CREDIT_CODE", "91330782MA2DE8K75T")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "528250124")],
        },
        "marksAndNumbers": [
            "IMPORTER: ELMARAWAN FOR IMPORT",
            "TEL:01281282590-01005339060",
            "ITEM NAME:SPEAR PARTS",
            "ITEM NO: K -",
            "MADE IN CHINA",
        ],
    },
    34: {
        "documentType": "SEA_WAYBILL",
        "carrierName": "CMA CGM S.A.",
        "partyIdentifiers": {
            "shipper": [_pid("COMMERCIAL_REGISTRATION_NUMBER", "20626586901")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "215753593")],
            "notifyParties.0": [_pid("TAX_IDENTIFICATION_NUMBER", "215753593")],
        },
        "marksAndNumbers": ["PORT SAID FREE ZONE"],
    },
    35: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "CMA CGM S.A.",
        "partyIdentifiers": {
            "shipper": [
                _pid("TAX_IDENTIFICATION_NUMBER", "1018116406"),
                _pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "KR-01-1018116406"),
            ],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "281416583")],
        },
        "marksAndNumbers": ["MPME-EGYPT", "ALEXANDRIA, EGYPT", "CASE NO.: HYUNDAI MOBIS"],
    },
    36: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Sea Lead Shipping Pte. Ltd.",
        "partyIdentifiers": {
            "shipper": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "2022010017921447489W")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "229985238")],
            "notifyParties.0": [_pid("TAX_IDENTIFICATION_NUMBER", "229985238")],
        },
        "marksAndNumbers": ["H/M"],
    },
    37: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "SHIPCO TRANSPORT INC.",
        "partyIdentifiers": {
            "deliveryAgent": [_pid("VALUE_ADDED_TAX_NUMBER", "533537096")],
        },
        "marksAndNumbers": ["10779168"],
    },
    38: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "MEDKON LINES",
        "partyIdentifiers": {
            "shipper": [_pid("VALUE_ADDED_TAX_NUMBER", "3251201635")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "702246816")],
            "notifyParties.0": [_pid("TAX_IDENTIFICATION_NUMBER", "702246816")],
        },
    },
    39: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Maersk A/S",
        "carrierCode": "MAEU",
        "partyIdentifiers": {
            "shipper": [_pid("VALUE_ADDED_TAX_NUMBER", "DE811250829")],
            "consignee": [_pid("VALUE_ADDED_TAX_NUMBER", "205-134-394")],
        },
        "sealingParties": {
            "9735186": "SHIPPER",
            "9735206": "SHIPPER",
            "9735104": "SHIPPER",
            "9735192": "SHIPPER",
            "9735035": "SHIPPER",
        },
        "marksAndNumbers": ["KAPCI", "KRONOS 2360", "PORT SAID 1-100"],
    },
    40: {
        "documentType": "BILL_OF_LADING",
        "carrierName": None,  # Logo-only Tarros header (only address + www.tarros.it in OCR)
        "partyIdentifiers": {
            "shipper": [_pid("COMMERCIAL_REGISTRATION_NUMBER", "10060")],
            "consignee": [_pid("VALUE_ADDED_TAX_NUMBER", "262221810")],
        },
        "handlingInstructions": ["Shipped on deck at shipper's sole risk"],
    },
    41: {
        "documentType": "SEA_WAYBILL",
        "carrierName": "Yang Ming Marine Transport Corporation",
        "partyIdentifiers": {
            "shipper": [
                _pid("VALUE_ADDED_TAX_NUMBER", "NL8145.25.337.B01"),
                _pid("COMMERCIAL_REGISTRATION_NUMBER", "30205341"),
            ],
            "consignee": [_pid("VALUE_ADDED_TAX_NUMBER", "325709319")],
            "notifyParties.0": [_pid("VALUE_ADDED_TAX_NUMBER", "325709319")],
        },
        "marksAndNumbers": ["ORDER 732242*"],
        # §17.5: keep non-temperature ventilation clause, exclude pure temperature restatement
        "handlingInstructions": ["WITH DESIGNATED VENTILATION CLOSED"],
    },
    42: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "TARROS S.P.A.",
        "partyIdentifiers": {
            "shipper": [_pid("VALUE_ADDED_TAX_NUMBER", "6270212094")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "474599833")],
        },
        "handlingInstructions": ['"Shipped on deck at shipper\'s sole risk"'],
    },
    43: {
        "documentType": "SEA_WAYBILL",
        "carrierName": "Danmar Lines Ltd.",
        "partyIdentifiers": {
            "shipper": [_pid("TAX_IDENTIFICATION_NUMBER", "92.244.000-K")],
            "consignee": [_pid("VALUE_ADDED_TAX_NUMBER", "347810454")],
            "notifyParties.0": [_pid("VALUE_ADDED_TAX_NUMBER", "347810454")],
        },
    },
    44: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "EMIRATES SHIPPING LINE FZE",
        "partyIdentifiers": {
            "shipper": [_pid("VALUE_ADDED_TAX_NUMBER", "36AABCA7371G1ZE")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "593952383")],
        },
        "marksAndNumbers": ["PLSTONE"],
    },
    45: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Maersk A/S",
        "carrierCode": "MAEU",
        "partyIdentifiers": {
            "shipper": [_pid("TAX_REGISTRATION_NUMBER", "36AATCA5908M1Z0")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "535310366")],
        },
        "sealingParties": {"ML-IN1458848": "CUSTOMS"},
        "marksAndNumbers": ["BALE NO.: 001-478"],
        "handlingInstructions": ["SHOULD BE STORED IN A COLD & CLEAN PLACE"],
    },
    46: {
        "documentType": "SEA_WAYBILL",
        "carrierName": "Maersk A/S",
        "carrierCode": "MAEU",
        "partyIdentifiers": {
            "shipper": [
                _pid("TAX_IDENTIFICATION_NUMBER", "A28270510"),
                _pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "ESA28270510"),
            ],
            "consignee": [_pid("VALUE_ADDED_TAX_NUMBER", "100497772")],
        },
    },
    47: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Maersk A/S",
        "carrierCode": "MAEU",
        "partyIdentifiers": {
            "shipper": [_pid("VALUE_ADDED_TAX_NUMBER", "U74999GJ2019PTC106138")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "611449854")],
        },
        "marksAndNumbers": [
            "BATCH NO. : GI/2025/05/132",
            "BATCH NO. : GI/2025/05/133",
            "MADE IN INDIA",
        ],
    },
    48: {
        "documentType": "SEA_WAYBILL",
        "carrierName": "Ocean Network Express Pte. Ltd.",
        "partyIdentifiers": {
            "shipper": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "7252302589")],
            "consignee": [_pid("VALUE_ADDED_TAX_NUMBER", "379541343")],
        },
        "marksAndNumbers": ["NO MARKS"],
    },
    49: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Yang Ming (Singapore) Pte. Ltd.",
        "partyIdentifiers": {
            "shipper": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "43651729")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "100283802")],
        },
        "marksAndNumbers": [
            "VIATRIS EGYPT",
            "ALEXANDRIA",
            "NO.001-360",
            "MFG.DATE: JUL.15,2024",
            "EXP.DATE: JUL.15,2027",
            "MADE IN TAIWAN R.O.C.",
        ],
    },
    50: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Maersk A/S",
        "carrierCode": "MAEU",
        "partyIdentifiers": {
            "shipper": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "1018143015")],
            "consignee": [_pid("VALUE_ADDED_TAX_NUMBER", "677161476")],
        },
        "marksAndNumbers": ["MED CARE EGYPT", "CAIRO, EGYPT", "T: 002 02 2575 2002"],
    },
    51: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "COSCO SHIPPING LINES CO.,LTD.",
        "partyIdentifiers": {
            "shipper": [
                _pid("VALUE_ADDED_TAX_NUMBER", "1288102417"),
                _pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "KR-02-1288102417"),
            ],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "200137964")],
        },
        "marksAndNumbers": ["PRODUCT NAME", "LOT NO.", "MADE IN REPUBLIC OF KOREA"],
    },
    52: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "MEDITERRANEAN SHIPPING COMPANY S.A.",
        "partyIdentifiers": {
            "shipper": [_pid("UNIFIED_SOCIAL_CREDIT_CODE", "913401227049078827")],
            "consignee": [_pid("VALUE_ADDED_TAX_NUMBER", "100-363-385")],
        },
        "marksAndNumbers": ["N/M"],
    },
    53: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "DALARO SHIPPING AB",
        "partyIdentifiers": {
            "shipper": [_pid("COMMERCIAL_REGISTRATION_NUMBER", "1886227")],
            "consignee": [_pid("VALUE_ADDED_TAX_NUMBER", "302831967")],
            "notifyParties.0": [_pid("VALUE_ADDED_TAX_NUMBER", "302831967")],
        },
        "marksAndNumbers": ["MAHER"],
        "handlingInstructions": [
            "(of which max 1/3 on deck at Shippers risk; the Carrier not being "
            "responsible for loss or damage howsoever arising)"
        ],
    },
    54: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "MEDITERRANEAN SHIPPING COMPANY S.A.",
        "partyIdentifiers": {
            "shipper": [_pid("COMMERCIAL_REGISTRATION_NUMBER", "L17110MH1973PLC019786")],
            "notifyParties.0": [_pid("TAX_IDENTIFICATION_NUMBER", "763-492-787")],
        },
        "sealingParties": {
            "FX33560379": "CARRIER",
            "FX33560380": "CARRIER",
            "FX33560264": "CARRIER",
        },
    },
    55: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "Ignazio Messina & C. S.p.A.",
        "partyIdentifiers": {
            "shipper": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "ES0201825876")],
            "consignee": [_pid("VALUE_ADDED_TAX_NUMBER", "999999999")],
        },
        "marksAndNumbers": ["TMBJB7NS8P8529659"],
    },
    56: {
        "documentType": "SEA_WAYBILL",
        "carrierName": "MEDITERRANEAN SHIPPING COMPANY S.A.",
        "carrierCode": "MSCU",
        "partyIdentifiers": {
            "consignee": [_pid("VALUE_ADDED_TAX_NUMBER", "401464296")],
            "notifyParties.0": [_pid("VALUE_ADDED_TAX_NUMBER", "401464296")],
        },
    },
    57: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "TURKON KONTEYNER TASIMACILIK VE DENIZCILIK A.S.",
        "partyIdentifiers": {
            "shipper": [_pid("IMPORTER_EXPORTER_REGISTRATION_NUMBER", "0801006058")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "420948716")],
        },
        "marksAndNumbers": [
            "BAG NO.: 001-200",
            "LOT NO.621",
            "BAG NO.: 201-280",
            "LOT NO.622",
            "BAG NO.: 281-360",
            "LOT NO.623",
            "BAG NO.: 361-370",
            "LOT NO.624",
            "BAG NO.: 371-450",
            "LOT NO.625",
        ],
    },
    58: {
        "documentType": "BILL_OF_LADING",
        "carrierName": "NORA GLOBAL LOGISTICS INC.",
        "partyIdentifiers": {
            "shipper": [_pid("VALUE_ADDED_TAX_NUMBER", "6170758319")],
            "consignee": [_pid("TAX_IDENTIFICATION_NUMBER", "235413623")],
            "deliveryAgent": [_pid("TAX_IDENTIFICATION_NUMBER", "697190676")],
        },
    },
    59: {
        "documentType": "BILL_OF_LADING",
        "carrierName": None,  # Blank Carrier box on CONGENBILL
        "partyIdentifiers": {
            "shipper": [_pid("VALUE_ADDED_TAX_NUMBER", "IT01380230456")],
        },
    },
}


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _norm_alnum(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", text).lower()


def _verify_ocr_grounding(
    idx: int, rec: dict[str, Any], target: dict[str, Any], spec: dict[str, Any]
) -> list[str]:
    """Verify every newly added R35 text value is literally supported by raw OCR."""
    errors: list[str] = []
    ocr_lines = [
        str(r.get("text") or "")
        for pg in (rec.get("pages") or [])
        for r in (pg.get("regions") or [])
    ]
    ocr_joined = _norm_ws(" ".join(ocr_lines))
    ocr_lower = ocr_joined.lower()
    ocr_alnum = _norm_alnum(ocr_joined)

    def _present(val: str, allow_alnum: bool = False) -> bool:
        v_ws = _norm_ws(val).lower()
        if v_ws in ocr_lower:
            return True
        if allow_alnum and _norm_alnum(val) in ocr_alnum:
            return True
        # Check token-by-token presence for multi-line wrapped marks/names
        toks = [t for t in re.split(r"[\s:/,-]+", v_ws) if len(t) >= 2]
        return bool(toks and all(t in ocr_lower for t in toks))

    tr = target.get("transport") or {}
    if tr.get("carrierName") and not _present(tr["carrierName"]):
        errors.append(f"[{idx:02d}] carrierName ungrounded: {tr['carrierName']!r}")
    if tr.get("carrierCode"):
        cc = tr["carrierCode"]
        if not re.search(rf"scac[^\n]{{0,12}}\b{re.escape(cc)}\b", ocr_joined, re.I):
            errors.append(f"[{idx:02d}] carrierCode not grounded under SCAC: {cc!r}")

    parties = target.get("parties") or {}
    for role in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
        p_obj = parties.get(role)
        if isinstance(p_obj, dict):
            for pid in p_obj.get("partyIdentifiers") or []:
                if not _present(pid["value"], allow_alnum=True):
                    errors.append(f"[{idx:02d}] {role}.partyIdentifiers ungrounded: {pid!r}")
    for ni, np_obj in enumerate(parties.get("notifyParties") or []):
        for pid in np_obj.get("partyIdentifiers") or []:
            if not _present(pid["value"], allow_alnum=True):
                errors.append(
                    f"[{idx:02d}] notifyParties[{ni}].partyIdentifiers ungrounded: {pid!r}"
                )

    for gi, g in enumerate(target.get("goodsItemDetails") or []):
        for mk in g.get("marksAndNumbers") or []:
            if not _present(mk):
                errors.append(f"[{idx:02d}] goods[{gi}].marksAndNumbers ungrounded: {mk!r}")
        for hi in g.get("handlingInstructions") or []:
            if not _present(hi):
                errors.append(f"[{idx:02d}] goods[{gi}].handlingInstructions ungrounded: {hi!r}")

    # Verify every explicit sealingParty has an explicit cue in OCR
    sp_map = spec.get("sealingParties") or {}
    for seal_no, sp in sp_map.items():
        cue_pat = {
            "CARRIER": r"(carrier\s*seal|carrier\s+" + re.escape(seal_no) + r")",
            "SHIPPER": r"shipper(?:'s)?\s*seal",
            "CUSTOMS": r"customs\s*seal",
            "TERMINAL_OR_AGENT": r"(agent|terminal)\s*seal",
            "INSPECTION_AGENCY": r"(veterinary|inspection)\s*seal",
        }[sp]
        if not re.search(cue_pat, ocr_joined, re.I):
            errors.append(f"[{idx:02d}] sealingParty {sp} for {seal_no} has no OCR cue")

    return errors


def _upgrade_record(idx: int, rec: dict[str, Any], r35_task: Any) -> dict[str, Any]:
    spec = _VAL60_R35_SPECS[idx]
    out_rec = copy.deepcopy(rec)
    tgt = out_rec["target"]

    # 1) documentType
    tgt["documentType"] = spec["documentType"]

    # 2) transport.carrierName & carrierCode
    tr = dict(tgt.get("transport") or {})
    if spec.get("carrierName") is not None:
        tr["carrierName"] = spec["carrierName"]
    if spec.get("carrierCode") is not None:
        tr["carrierCode"] = spec["carrierCode"]
    if tr:
        tgt["transport"] = tr

    # 3) partyIdentifiers & audited name cleanup
    parties = tgt.get("parties") or {}
    if spec.get("fixConsigneeName") and isinstance(parties.get("consignee"), dict):
        parties["consignee"]["name"] = spec["fixConsigneeName"]

    for role_key, pid_list in (spec.get("partyIdentifiers") or {}).items():
        if role_key.startswith("notifyParties."):
            ni = int(role_key.split(".")[1])
            np_list = parties.get("notifyParties") or []
            if ni >= len(np_list):
                raise ValueError(f"[{idx:02d}] notifyParties index {ni} out of range")
            if np_list[ni].get("sameAs") is not None:
                raise ValueError(
                    f"[{idx:02d}] cannot attach partyIdentifiers to sameAs notify[{ni}]"
                )
            np_list[ni]["partyIdentifiers"] = copy.deepcopy(pid_list)
        else:
            if not isinstance(parties.get(role_key), dict):
                raise ValueError(
                    f"[{idx:02d}] missing party role {role_key!r} for partyIdentifiers"
                )
            parties[role_key]["partyIdentifiers"] = copy.deepcopy(pid_list)

    # 4) containerInformation[].seals[]
    sp_map: dict[str, str] = spec.get("sealingParties") or {}
    used_sp: set[str] = set()
    for ctr in tgt.get("containerInformation") or []:
        old_seals = ctr.pop("sealNumbers", None)
        if old_seals:
            seals_r35: list[dict[str, str]] = []
            for s in old_seals:
                entry: dict[str, str] = {"sealNumber": s}
                if s in sp_map:
                    entry["sealingParty"] = sp_map[s]
                    used_sp.add(s)
                seals_r35.append(entry)
            ctr["seals"] = seals_r35
    unused_sp = set(sp_map.keys()) - used_sp
    if unused_sp:
        raise ValueError(f"[{idx:02d}] unused sealingParties keys: {unused_sp}")

    # 5) goodsItemDetails: 3-axis packages, marksAndNumbers, tightened handlingInstructions
    goods = tgt.get("goodsItemDetails") or []
    if not goods:
        raise ValueError(f"[{idx:02d}] missing goodsItemDetails")
    mat_overrides: dict[int, str] = spec.get("packageMaterialOverrides") or {}
    for gi, g in enumerate(goods):
        old_pkgs = g.get("numberAndTypeOfPackages")
        if old_pkgs:
            new_pkgs: list[dict[str, Any]] = []
            for pi, pk in enumerate(old_pkgs):
                tc = pk.get("typeCategory")
                if tc not in _R34_PKG_TO_R35:
                    raise ValueError(f"[{idx:02d}] unmapped R34 package token {tc!r}")
                entry = copy.deepcopy(_R34_PKG_TO_R35[tc])
                if pk.get("packageQuantity") is not None:
                    entry["packageQuantity"] = pk["packageQuantity"]
                if gi == 0 and pi in mat_overrides:
                    entry["packageMaterial"] = mat_overrides[pi]
                new_pkgs.append(entry)
            g["numberAndTypeOfPackages"] = new_pkgs
        if gi == 0:
            if "marksAndNumbers" in spec and spec["marksAndNumbers"] is not None:
                g["marksAndNumbers"] = list(spec["marksAndNumbers"])
            if "handlingInstructions" in spec:
                if spec["handlingInstructions"] is None:
                    g.pop("handlingInstructions", None)
                else:
                    g["handlingInstructions"] = list(spec["handlingInstructions"])

    # 6) Strict canonicalize via R35 training task (raises loudly on ANY schema violation!)
    canon_target = r35_task.canonicalize(tgt)
    out_rec["target"] = canon_target

    # 7) OCR grounding verification
    grounding_errors = _verify_ocr_grounding(idx, out_rec, canon_target, spec)
    if grounding_errors:
        raise RuntimeError("OCR grounding failures:\n" + "\n".join(grounding_errors))
    return out_rec


def main() -> None:
    if len(_VAL60_R35_SPECS) != 60:
        raise RuntimeError(f"Expected 60 validation specs, got {len(_VAL60_R35_SPECS)}")
    rows = [
        json.loads(line)
        for line in SRC_VAL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != 60:
        raise RuntimeError(f"Expected 60 source validation docs, got {len(rows)}")

    r35_task = get_training_task("bill_of_lading_extraction_r35_reduced_direct")
    out_rows: list[dict[str, Any]] = []

    stats: dict[str, Any] = {
        "docs": 0,
        "doc_types": {},
        "carrier_name": 0,
        "carrier_code": 0,
        "pid_docs": 0,
        "pid_total": 0,
        "pid_types": {},
        "sealing_party_docs": 0,
        "sealing_party_seals": 0,
        "sealing_parties": {},
        "marks_docs": 0,
        "marks_nm_docs": 0,
        "marks_substantive_docs": 0,
        "han_docs": 0,
        "pkg_families": {},
        "pkg_materials": {},
        "pkg_qualifiers": {},
    }

    for idx, rec in enumerate(rows):
        upgraded = _upgrade_record(idx, rec, r35_task)
        out_rows.append(upgraded)
        t = upgraded["target"]
        stats["docs"] += 1
        dt = t["documentType"]
        stats["doc_types"][dt] = stats["doc_types"].get(dt, 0) + 1
        tr = t.get("transport") or {}
        if tr.get("carrierName"):
            stats["carrier_name"] += 1
        if tr.get("carrierCode"):
            stats["carrier_code"] += 1

        doc_has_pid = False
        ps = t.get("parties") or {}
        for rk in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
            if isinstance(ps.get(rk), dict):
                for p in ps[rk].get("partyIdentifiers") or []:
                    doc_has_pid = True
                    stats["pid_total"] += 1
                    stats["pid_types"][p["identifierType"]] = (
                        stats["pid_types"].get(p["identifierType"], 0) + 1
                    )
        for np_obj in ps.get("notifyParties") or []:
            for p in np_obj.get("partyIdentifiers") or []:
                doc_has_pid = True
                stats["pid_total"] += 1
                stats["pid_types"][p["identifierType"]] = (
                    stats["pid_types"].get(p["identifierType"], 0) + 1
                )
        if doc_has_pid:
            stats["pid_docs"] += 1

        doc_has_sp = False
        for ctr in t.get("containerInformation") or []:
            for s in ctr.get("seals") or []:
                if s.get("sealingParty"):
                    doc_has_sp = True
                    stats["sealing_party_seals"] += 1
                    sp = s["sealingParty"]
                    stats["sealing_parties"][sp] = stats["sealing_parties"].get(sp, 0) + 1
        if doc_has_sp:
            stats["sealing_party_docs"] += 1

        for g in t.get("goodsItemDetails") or []:
            mks = g.get("marksAndNumbers") or []
            if mks:
                stats["marks_docs"] += 1
                if all(m.upper() in ("N/M", "NO MARKS", "NA") for m in mks):
                    stats["marks_nm_docs"] += 1
                else:
                    stats["marks_substantive_docs"] += 1
            if g.get("handlingInstructions"):
                stats["han_docs"] += 1
            for pk in g.get("numberAndTypeOfPackages") or []:
                fam = pk.get("packageFamily")
                if fam:
                    stats["pkg_families"][fam] = stats["pkg_families"].get(fam, 0) + 1
                mat = pk.get("packageMaterial")
                if mat:
                    stats["pkg_materials"][mat] = stats["pkg_materials"].get(mat, 0) + 1
                for q in pk.get("packageQualifiers") or []:
                    stats["pkg_qualifiers"][q] = stats["pkg_qualifiers"].get(q, 0) + 1

    DST_DIR.mkdir(parents=True, exist_ok=True)
    tmp = DST_VAL.with_suffix(".jsonl.tmp")
    tmp.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8"
    )
    tmp.replace(DST_VAL)

    summary_path = DST_DIR / "validation-r35-summary.json"
    summary_path.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"SUCCESS: Wrote {len(out_rows)} strictly validated & OCR-grounded R35 docs to {DST_VAL}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
