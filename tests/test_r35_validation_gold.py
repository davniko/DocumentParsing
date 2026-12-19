"""Unit tests for the deterministic R35 real-validation gold grounding & policy gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from document_ocr.labeling_agents.r35_validation_gold import (
    compute_leaf_diff,
    is_valid_imo_number,
    is_valid_iso6346,
    normalize_r35_countries,
    run_r35_deterministic_gate,
)
from document_ocr.synthesis.country_presentations import DEFAULT_MANIFEST_SHA256, Registry

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def country_registry() -> Registry:
    return Registry.load(REPO_ROOT, expected_sha256=DEFAULT_MANIFEST_SHA256)


def _minimal_valid_target() -> dict[str, Any]:
    return {
        "documentType": "BILL_OF_LADING",
        "billOfLadingNumber": "MEDUVD316836",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {
                "name": "ACME EXPORTS LTD",
                "addressLine": "10 HARBOUR ROAD, SHANGHAI, CHINA",
                "country": "CHINA",
                "partyIdentifiers": [
                    {
                        "identifierType": "UNIFIED_SOCIAL_CREDIT_CODE",
                        "value": "91340104MA2NKH314U",
                    }
                ],
            },
            "consignee": {
                "name": "NILE TRADING CO",
                "addressLine": "CAIRO, EGYPT",
                "country": "EGYPT",
            },
        },
        "transport": {
            "carrierName": "MEDITERRANEAN SHIPPING COMPANY S.A.",
            "carrierCode": "MSCU",
            "vesselName": "MSC ANNA",
            "voyageNumber": "FT350W",
            "vesselImoNumber": "9777204",
        },
        "containerInformation": [
            {
                "equipmentIdentifier": "MEDU6731936",
                "sizeCategory": "TWENTY_FOOT_STANDARD_HEIGHT",
                "typeCategory": "GENERAL_PURPOSE",
                "seals": [{"sealNumber": "FX30838243"}],
            }
        ],
        "goodsItemDetails": [
            {
                "description": "INDUSTRIAL VALVES",
                "hsCodes": ["848180"],
                "marksAndNumbers": ["N/M"],
                "numberAndTypeOfPackages": [{"packageQuantity": 20, "packageFamily": "CARTON"}],
                "handlingInstructions": ["VENT.: 20 CBM/H"],
                "splitGoodsPlacement": [
                    {"equipmentIdentifier": "MEDU6731936", "packageQuantity": 20}
                ],
            }
        ],
        "freight": {"paymentArrangement": "prepaid"},
        "numberOfOriginals": 3,
    }


_CLEAN_OCR = """--- PAGE 1 ---
MEDITERRANEAN SHIPPING COMPANY S.A.
BILL OF LADING No. MEDUVD316836
SCAC Code : MSCU
SHIPPER: ACME EXPORTS LTD
10 HARBOUR ROAD, SHANGHAI, CHINA
USCI: 91340104MA2NKH314U
CONSIGNEE: NILE TRADING CO
CAIRO, EGYPT
VESSEL: MSC ANNA / FT350W IMO: 9777204
MEDU6731936 20GP SEAL: FX30838243
N/M 20 CARTONS INDUSTRIAL VALVES HS CODE: 8481.80
VENT.: 20 CBM/H
FREIGHT PREPAID
NO. OF ORIGINALS: 3
"""


def test_iso6346_and_imo_validators() -> None:
    assert is_valid_iso6346("MEDU6731936") is True
    assert is_valid_iso6346("MEDU6731937") is False
    assert is_valid_iso6346("0TPU6538186") is False
    assert is_valid_imo_number("9777204") is True
    assert is_valid_imo_number("9777205") is False


def test_clean_target_passes_zero_errors(country_registry: Registry) -> None:
    canonical, findings = run_r35_deterministic_gate(
        _minimal_valid_target(),
        _CLEAN_OCR,
        country_registry=country_registry,
    )
    assert canonical is not None
    assert [f for f in findings if f.severity == "error"] == []


def test_gate_catches_image_repaired_container_id(country_registry: Registry) -> None:
    """When PP-OCRv6 prints '0TPU6538186' and model repairs to 'OTPU...', gate MUST fail loudly."""
    target = _minimal_valid_target()
    # Suppose valid ISO container MRKU8504207 is NOT in OCR (OCR had corrupted 0RKU8504207)
    target["containerInformation"][0]["equipmentIdentifier"] = "MRKU8504207"
    target["goodsItemDetails"][0]["splitGoodsPlacement"][0]["equipmentIdentifier"] = "MRKU8504207"
    corrupted_ocr = _CLEAN_OCR.replace("MEDU6731936", "0RKU8504207")
    _, findings = run_r35_deterministic_gate(
        target, corrupted_ocr, country_registry=country_registry
    )
    codes = {f.code for f in findings if f.severity == "error"}
    assert "ungrounded_equipment_identifier" in codes


def test_gate_catches_scac_without_heading_acid_and_policy_bans(country_registry: Registry) -> None:
    target = _minimal_valid_target()
    # 1. Remove SCAC heading from OCR while keeping carrierCode
    ocr_no_scac = _CLEAN_OCR.replace("SCAC Code : MSCU", "CODE: MSCU")
    # 2. Inject 19-digit Egypt ACID into partyIdentifiers
    target["parties"]["consignee"]["partyIdentifiers"] = [
        {"identifierType": "OTHER_PARTY_IDENTIFIER", "value": "6629245252024030070"}
    ]
    # 3. Inject forbidden temperature & bonded warehouse clause into handlingInstructions
    target["goodsItemDetails"][0]["handlingInstructions"] = [
        "TEMP.: 1 °C",
        "CARGO IN TRANSIT TO MERGHEM BONDED WAREHOUSE",
    ]
    # 4. Inject container ID into marksAndNumbers
    target["goodsItemDetails"][0]["marksAndNumbers"] = ["MEDU6731936"]
    # 5. Generic DESTINATION paymentPlace
    target["freight"]["paymentPlace"] = {"name": "DESTINATION"}
    # 6. SEA_WAYBILL with negotiable
    target["documentType"] = "SEA_WAYBILL"
    target["negotiability"] = "negotiable"

    _, findings = run_r35_deterministic_gate(
        target,
        ocr_no_scac
        + "\n6629245252024030070\nTEMP.: 1 °C\nCARGO IN TRANSIT TO MERGHEM BONDED WAREHOUSE",
        country_registry=country_registry,
    )
    err_codes = {f.code for f in findings if f.severity == "error"}
    assert "carrier_code_without_scac_heading" in err_codes
    assert "egypt_acid_in_party_identifiers" in err_codes
    assert "temperature_setpoint_in_handling" in err_codes
    assert "commercial_or_customs_clause_in_handling" in err_codes
    assert "iso_container_in_marks" in err_codes
    assert "generic_destination_payment_place" in err_codes
    assert "swb_must_be_non_negotiable" in err_codes


def test_country_normalization_and_leaf_diff(country_registry: Registry) -> None:
    target = _minimal_valid_target()
    target["parties"]["shipper"]["country"] = "U.A.E."
    norm, changes, errs = normalize_r35_countries(target, country_registry)
    assert errs == []
    assert norm["parties"]["shipper"]["country"] == "UNITED ARAB EMIRATES"
    assert len(changes) == 1

    diff = compute_leaf_diff(_minimal_valid_target(), norm)
    assert not diff["exact_match"]
    assert len(diff["changed"]) == 1
    assert diff["changed"][0]["path"] == "parties.shipper.country"


def test_alphanumeric_chinese_exporter_code_not_flagged_as_egypt_acid(
    country_registry: Registry,
) -> None:
    """Regression for P04: 'CN-02-91320281782745022E' has 19 digits + letters, NOT Egypt ACID."""
    target = _minimal_valid_target()
    target["parties"]["shipper"]["partyIdentifiers"].append(
        {
            "identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER",
            "value": "CN-02-91320281782745022E",
        }
    )
    ocr = _CLEAN_OCR + "\nEXPORTER NUMBER: CN-02-91320281782745022E\n"
    _, findings = run_r35_deterministic_gate(target, ocr, country_registry=country_registry)
    assert [f for f in findings if f.severity == "error"] == []


def test_unattached_importer_tax_id_emits_warning(country_registry: Registry) -> None:
    """Regression for P09: cargo-body 'Egyptian Importer Tax ID' left unattached warns Pass 2."""
    target = _minimal_valid_target()
    ocr = _CLEAN_OCR + "\nEgyptian Importer Tax ID: 100134491\n"
    _, findings = run_r35_deterministic_gate(target, ocr, country_registry=country_registry)
    warn_codes = {f.code for f in findings if f.severity == "warning"}
    assert "unattached_importer_tax_id" in warn_codes


def test_pass_a1_unprinted_computed_total_and_pass_a2_casing_gate(
    country_registry: Registry,
) -> None:
    """Regression for P08: unprinted sums fail Pass A1; casing diffs warn Pass A2."""
    target = _minimal_valid_target()
    target["goodsItemDetails"][0]["numberAndTypeOfPackages"] = [
        {"packageQuantity": 9614, "packageFamily": "PIECE"}
    ]
    target["goodsItemDetails"][0]["grossWeight"] = {"value": 142561.708, "unit": "kilogram"}
    target["parties"]["shipper"]["name"] = "Acme Exports Ltd"  # OCR prints ACME EXPORTS LTD
    target["parties"]["shipper"]["contactDetails"] = {"emailAddresses": ["JEFFERINE0BLT.COM CN"]}
    _, findings = run_r35_deterministic_gate(target, _CLEAN_OCR, country_registry=country_registry)
    err_paths = {f.path for f in findings if f.code == "unprinted_computed_total"}
    assert "goodsItemDetails[0].numberAndTypeOfPackages[0].packageQuantity" in err_paths
    assert "goodsItemDetails[0].grossWeight.value" in err_paths
    err_codes = {f.code for f in findings if f.severity == "error"}
    assert "invalid_email_format" in err_codes
    warn_codes = {f.code for f in findings if f.severity == "warning"}
    assert "source_casing_mismatch" in warn_codes

    # Regression for P01/V23/V14: omitted IMO (including LLOYDSIMO) & dotted ISO container
    target_no_imo = _minimal_valid_target()
    target_no_imo["transport"].pop("vesselImoNumber", None)
    target_no_imo.pop("containerInformation", None)
    target_no_imo["goodsItemDetails"][0].pop("splitGoodsPlacement", None)
    ocr_extra = _CLEAN_OCR.replace("IMO NUMBER: 9777204", "LLOYDSIMO NUMBER: 9777204") + (
        "\nEISU 220.368-7\n"
    )
    _, imo_findings = run_r35_deterministic_gate(
        target_no_imo, ocr_extra, country_registry=country_registry
    )
    extra_warns = {f.code for f in imo_findings if f.severity == "warning"}
    assert "unextracted_vessel_imo" in extra_warns
    assert "unextracted_valid_iso_container" in extra_warns
