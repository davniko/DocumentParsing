"""Unit tests for R35 direct decoder contract, task registration, Rec. 21 resolver, and metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, get_args

import pytest

from document_ocr.label_schemas.bill_of_lading_r35 import (
    R35_DEF_KEY_ORDER,
    R35_ROOT_KEY_ORDER,
    BillOfLadingR35DirectTarget,
    PackageFamilyR35,
    PackagesR35,
    resolve_r35_package_to_rec21,
)
from document_ocr.synthesis.direct_layout.r35_scenario_sampler import compute_iso6346_check_digit
from document_ocr.training.config import load_training_config
from document_ocr.training.grpo_config import load_grpo_training_config
from document_ocr.training.grpo_rewards import _leaf_metric_fact_counts
from document_ocr.training.metrics import structured_metrics
from document_ocr.training.samplers import extract_ipf_features
from document_ocr.training.tasks import get_training_task

_VALID_EQ_ID = "MRDU123456" + compute_iso6346_check_digit("MRDU", "123456")


def _sample_r35_target() -> dict[str, Any]:
    return {
        "documentType": "BILL_OF_LADING",
        "billOfLadingNumber": "MRDN202612345",
        "bookingNumber": "BKMR9876543",
        "negotiability": "non_negotiable",
        "parties": {
            "shipper": {
                "name": "NORDIC POLYMERS GMBH",
                "addressLine": "HAFENSTRASSE 12 HAMBURG GERMANY",
                "country": "GERMANY",
                "partyIdentifiers": [
                    {"identifierType": "VALUE_ADDED_TAX_NUMBER", "value": "DE123456789"},
                    {
                        "identifierType": "ECONOMIC_OPERATOR_REGISTRATION_NUMBER",
                        "value": "DE987654321",
                    },
                ],
            },
            "consignee": {
                "name": "AL GULF TRADING LLC",
                "addressLine": "JEBEL ALI FREE ZONE DUBAI UAE",
                "country": "UNITED ARAB EMIRATES",
                "partyIdentifiers": [
                    {"identifierType": "TAX_REGISTRATION_NUMBER", "value": "100123456789003"},
                ],
            },
            "notifyParties": [
                {"sameAs": "consignee"},
            ],
        },
        "transport": {
            "carrierName": "MERIDIAN OCEAN LINES LTD.",
            "carrierCode": "MRDN",
            "vesselName": "ATLANTIC HORIZON",
            "voyageNumber": "412E",
        },
        "route": {
            "portOfLoading": {"name": "HAMBURG", "country": "GERMANY"},
            "portOfDischarge": {"name": "JEBEL ALI", "country": "UNITED ARAB EMIRATES"},
        },
        "serviceMode": {
            "loadMode": "FULL_CONTAINER_LOAD",
            "originHandover": "CONTAINER_YARD",
            "destinationHandover": "CONTAINER_YARD",
        },
        "containerInformation": [
            {
                "equipmentIdentifier": _VALID_EQ_ID,
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
                "seals": [
                    {"sealNumber": "ML-DE1234567", "sealingParty": "CARRIER"},
                    {"sealNumber": "SH998877", "sealingParty": "SHIPPER"},
                ],
            }
        ],
        "goodsItemDetails": [
            {
                "description": "POLYPROPYLENE RESIN GRANULES",
                "hsCodes": ["39021000"],
                "marksAndNumbers": ["AL GULF DUBAI", "LOT 44-99"],
                "numberAndTypeOfPackages": [
                    {
                        "packageQuantity": 40,
                        "packageFamily": "PALLET",
                        "packageMaterial": "PLASTIC",
                    },
                    {
                        "packageQuantity": 12,
                        "packageFamily": "OTHER_PACKAGE_TYPE",
                        "packageMaterial": "GLASS",
                        "typeOfPackages": "CARBOYS",
                    },
                ],
                "grossWeight": {"value": 18450.5, "unit": "kilogram"},
                "handlingInstructions": ["KEEP DRY"],
                "splitGoodsPlacement": [
                    {"equipmentIdentifier": _VALID_EQ_ID, "packageQuantity": 52},
                ],
            }
        ],
        "freight": {"paymentArrangement": "prepaid"},
        "numberOfOriginals": 3,
        "placeOfIssue": {"name": "HAMBURG"},
        "issueDate": "2026-12-10",
    }


def test_r35_task_schema_ordering_and_canonical_roundtrip() -> None:
    task = get_training_task("bill_of_lading_extraction_r35_reduced_direct")
    assert task.constraints is None
    schema = json.loads(task.prompt_schema_json())
    assert tuple(schema["properties"].keys()) == R35_ROOT_KEY_ORDER
    for def_name, expected_keys in R35_DEF_KEY_ORDER.items():
        assert tuple(schema["$defs"][def_name]["properties"].keys()) == expected_keys
    # Explicit null instruction preserved on negotiability and NotifyPartyR35.sameAs
    assert {"type": "null"} in schema["properties"]["negotiability"]["anyOf"]
    assert {"type": "null"} in schema["$defs"]["NotifyPartyR35"]["properties"]["sameAs"]["anyOf"]

    sample = _sample_r35_target()
    canonical = task.canonicalize(sample)
    assert list(canonical.keys()) == [k for k in R35_ROOT_KEY_ORDER if k in sample]
    serialized = task.serialize_target(canonical)
    assert json.loads(serialized) == canonical


def test_r35_package_mutual_exclusivity_and_validators() -> None:
    # Closed family must reject typeOfPackages
    with pytest.raises(ValueError, match="typeOfPackages must be omitted"):
        PackagesR35(packageQuantity=10, packageFamily="PALLET", typeOfPackages="PALLETS")

    # OTHER_PACKAGE_TYPE requires typeOfPackages
    with pytest.raises(ValueError, match="typeOfPackages is required"):
        PackagesR35(packageQuantity=10, packageFamily="OTHER_PACKAGE_TYPE")

    # Unsorted qualifiers rejected
    with pytest.raises(ValueError, match="unique and sorted"):
        PackagesR35(
            packageQuantity=10,
            packageFamily="DRUM",
            packageQualifiers=("OPEN_HEAD", "CLOSED_HEAD"),
        )

    # Legacy R34 sealNumbers rejected via extra="forbid"
    bad = _sample_r35_target()
    bad["containerInformation"][0]["sealNumbers"] = ["12345"]
    with pytest.raises(ValueError):
        BillOfLadingR35DirectTarget.model_validate(bad)


def test_r35_rec21_resolver_covers_all_44_families() -> None:
    families = get_args(PackageFamilyR35)
    assert len(families) == 44
    for fam in families:
        code, _ = resolve_r35_package_to_rec21(
            fam, type_of_packages="CARBOYS" if fam == "OTHER_PACKAGE_TYPE" else None
        )
        assert isinstance(code, str) and len(code) >= 2
    assert resolve_r35_package_to_rec21("DRUM", "PLASTIC", ["CLOSED_HEAD"]) == ("1H1", None)
    assert resolve_r35_package_to_rec21("PALLET", "PLASTIC") == ("PX", "PLASTIC PALLET")
    assert resolve_r35_package_to_rec21("OTHER_PACKAGE_TYPE", "GLASS", None, "CARBOYS") == (
        "PK",
        "CARBOYS",
    )


def test_r35_structured_metrics_and_seal_identity_alignment() -> None:
    task = get_training_task("bill_of_lading_extraction_r35_reduced_direct")
    ref = task.serialize_target(task.canonicalize(_sample_r35_target()))
    # Swap seal order and flip one sealingParty to test sealNumber alignment + category scoring
    pred_obj = _sample_r35_target()
    pred_obj["containerInformation"][0]["seals"] = [
        {"sealNumber": "SH998877", "sealingParty": "SHIPPER"},
        {"sealNumber": "ML-DE1234567", "sealingParty": "CUSTOMS"},
    ]
    pred = task.serialize_target(task.canonicalize(pred_obj))

    exact_metrics, _ = structured_metrics([ref], [ref], task)
    assert exact_metrics["extraction_composite_f1"] == 1.0
    assert exact_metrics["schema_valid"] == 1.0
    assert exact_metrics["category_value_f1"] == 1.0

    swapped_metrics, _ = structured_metrics([pred], [ref], task)
    assert swapped_metrics["schema_valid"] == 1.0
    assert swapped_metrics["cargo_relation_f1"] == 1.0
    # Only the single flipped sealingParty should miss; both sealNumbers align cleanly!
    assert 0.85 < swapped_metrics["category_value_f1"] < 1.0
    assert 0.90 < swapped_metrics["field_value_f1"] < 1.0


def test_r35_grpo_leaf_metric_fact_counts_matches_metrics() -> None:
    observed = frozenset(
        {
            "documentType",
            "containerInformation[0].equipmentIdentifier",
            "containerInformation[0].sizeCategory",
            "containerInformation[0].typeCategory",
            "containerInformation[0].seals[0].sealNumber",
            "containerInformation[0].seals[0].sealingParty",
            "parties.shipper.partyIdentifiers[0].identifierType",
            "parties.shipper.partyIdentifiers[0].value",
            "goodsItemDetails[0].numberAndTypeOfPackages[0].packageFamily",
            "goodsItemDetails[0].numberAndTypeOfPackages[0].packageMaterial",
            "goodsItemDetails[0].numberAndTypeOfPackages[0].packageQualifiers[0]",
        }
    )
    assert _leaf_metric_fact_counts(
        "documentType", observed_stripped=observed, mpci_aligned_v6=True
    ) == (0, 1)
    assert _leaf_metric_fact_counts(
        "containerInformation[0].equipmentIdentifier",
        observed_stripped=observed,
        mpci_aligned_v6=True,
    ) == (0, 3)
    assert _leaf_metric_fact_counts(
        "containerInformation[0].seals[0].sealingParty",
        observed_stripped=observed,
        mpci_aligned_v6=True,
    ) == (0, 1)
    assert _leaf_metric_fact_counts(
        "parties.shipper.partyIdentifiers[0].identifierType",
        observed_stripped=observed,
        mpci_aligned_v6=True,
    ) == (0, 1)
    assert _leaf_metric_fact_counts(
        "goodsItemDetails[0].numberAndTypeOfPackages[0].packageFamily",
        observed_stripped=observed,
        mpci_aligned_v6=True,
    ) == (0, 1)
    assert _leaf_metric_fact_counts(
        "goodsItemDetails[0].numberAndTypeOfPackages[0].packageMaterial",
        observed_stripped=observed,
        mpci_aligned_v6=True,
    ) == (0, 1)
    assert _leaf_metric_fact_counts(
        "goodsItemDetails[0].numberAndTypeOfPackages[0].packageQualifiers[0]",
        observed_stripped=observed,
        mpci_aligned_v6=True,
    ) == (0, 1)


def test_r35_extract_ipf_features_recognizes_seals() -> None:
    sealed = _sample_r35_target()
    assert "unsealed_container" not in extract_ipf_features(sealed)

    unsealed = _sample_r35_target()
    del unsealed["containerInformation"][0]["seals"]
    assert "unsealed_container" in extract_ipf_features(unsealed)


def test_r35_deployment_yaml_configs_parse_strictly() -> None:
    deploy_dir = Path(__file__).resolve().parents[1] / "configs" / "training" / "deployment"
    sft_cfg = load_training_config(deploy_dir / "r35_e10_spatial2d_donor_free_local_offline.yaml")
    dpo_cfg = load_grpo_training_config(
        deploy_dir / "r35_dr_grpo_span_dpo_r16_b64_donor_free_local.yaml"
    )
    grpo_cfg = load_grpo_training_config(
        deploy_dir / "r35_dr_grpo_greedy_rlvr_r16_b64_donor_free_local.yaml"
    )

    assert sft_cfg.task == "bill_of_lading_extraction_r35_reduced_direct"
    assert sft_cfg.task_constraints is None
    assert sft_cfg.model.spatial_embeddings is not None
    assert sft_cfg.model.spatial_embeddings.page_encoder_type == "hybrid_continuous"
    assert sft_cfg.model.spatial_embeddings.page_anchor_count == 5
    assert sft_cfg.model.spatial_embeddings.page_fourier_bands == 4
    assert sft_cfg.optimization.num_train_epochs == 10.0
    assert sft_cfg.evaluation.steps == 418
    assert sft_cfg.checkpoint.steps == 418
    assert sft_cfg.checkpoint.save_on_epoch_end is True
    assert sft_cfg.dataset.splits is not None
    assert sft_cfg.dataset.splits.train[0].sha256 != "0" * 64
    assert dpo_cfg.task == "bill_of_lading_extraction_r35_reduced_direct"
    assert dpo_cfg.task_constraints is None
    assert dpo_cfg.model.spatial_embeddings is not None
    assert dpo_cfg.model.spatial_embeddings.page_encoder_type == "hybrid_continuous"
    assert dpo_cfg.span_dpo.enabled is True
    assert grpo_cfg.task == "bill_of_lading_extraction_r35_reduced_direct"
    assert grpo_cfg.task_constraints is None
    assert grpo_cfg.model.spatial_embeddings is not None
    assert grpo_cfg.model.spatial_embeddings.page_encoder_type == "hybrid_continuous"
    assert grpo_cfg.span_credit.enabled is True
    assert grpo_cfg.off_policy_guidance.enabled is True
